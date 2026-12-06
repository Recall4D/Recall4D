"""Read Dynamic Replica sequences (DynamicStereo release) for long-video tracking evaluation.

Layout of the release (test split: 20 sequences x 900 frames, stereo)::

    <root>/frame_annotations_test.jgz          gzipped JSON, one entry per (sequence, camera, frame)
    <root>/test_XXX/<seq>_source_left/images/<seq>_source_left-0000.png
    <root>/test_XXX/<seq>_source_left/trajectories/000000.pth
    (the test_XXX grouping folders are optional; sequence folders are found by name)

Each frame's ``trajectories/*.pth`` holds the tracked points of the sequence at that frame
(same points, same order in every frame): 3D world positions (``traj_3d_world``), pixel
positions (``traj_2d``) and visibility (``verts_inds_vis``).  Cameras are given in the
PyTorch3D convention (X_view = X_world @ R + T, +x left, +y up) with ``ndc_isotropic``
intrinsics; they are converted to OpenCV w2c + pixel K here.  The conversion is checked
against ``traj_2d`` (median reprojection error, like the PointOdyssey reader).

We use the left camera only (monocular input), as is standard for tracking on DR.
"""

import glob
import gzip
import json
import os

import cv2
import numpy as np
import torch

KEYS_3D = ("traj_3d_world", "traj_3d", "trajs_3d")
KEYS_2D = ("traj_2d", "trajs_2d")
KEYS_VIS = ("verts_inds_vis", "visibility", "visibs", "vis")
FLIP = np.diag([-1.0, -1.0, 1.0])            # PyTorch3D view space -> OpenCV camera space


# ----------------------------------------------------------------------------- index
def find_annotations(root, split=None):
    """frame_annotations_<split>.jgz in / next to / one level below root.  split=None: the folder
    name of root (test / valid / train), then test, valid, train."""
    base = os.path.basename(os.path.normpath(root))
    splits = [split] if split else list(dict.fromkeys([base, "test", "valid", "train"]))
    parent = os.path.dirname(os.path.normpath(root))
    for sp in splits:
        cands = [os.path.join(root, f"frame_annotations_{sp}.jgz")]
        cands += sorted(glob.glob(os.path.join(root, "*", f"frame_annotations_{sp}.jgz")))
        if sp == base:                       # <data>/frame_annotations_valid.jgz next to <data>/valid
            cands.append(os.path.join(parent, f"frame_annotations_{sp}.jgz"))
        for c in cands:
            if os.path.isfile(c):
                return c
    raise FileNotFoundError(f"frame_annotations_<{'|'.join(splits)}>.jgz not found near {root}; pass --anno")


class DynamicReplicaIndex:
    """Frame annotations of one split, grouped per sequence (one camera)."""

    def __init__(self, root, anno=None, camera="left"):
        self.root = root
        self.anno = anno or find_annotations(root)
        with gzip.open(self.anno, "rt") as f:
            frames = json.load(f)
        self.seqs = {}
        for fr in frames:
            if fr.get("camera_name", camera) != camera:
                continue
            self.seqs.setdefault(fr["sequence_name"], []).append(fr)
        for v in self.seqs.values():
            v.sort(key=lambda fr: fr["frame_number"])
        self._dirs = None

    def sequences(self):
        return sorted(self.seqs)

    def base_dir(self, name):
        """Directory that the annotation paths (``<seq>_source_left/...``) are relative to."""
        if self._dirs is None:
            self._dirs = {}
            for d in glob.glob(os.path.join(self.root, "*_source_*")) + \
                    glob.glob(os.path.join(self.root, "*", "*_source_*")):
                self._dirs[os.path.basename(d)] = os.path.dirname(d)
        sub = self.seqs[name][0]["image"]["path"].split("/")[0]
        if sub not in self._dirs:
            raise FileNotFoundError(f"{sub} not found under {self.root} (or one level below)")
        return self._dirs[sub]


# ----------------------------------------------------------------------------- cameras
def opencv_camera(viewpoint, H, W, transpose=True, half_pixel=False):
    """PyTorch3D (R, T, ndc_isotropic focal / principal point) -> OpenCV w2c (4x4), K (3x3)."""
    R = np.asarray(viewpoint["R"], np.float64)
    T = np.asarray(viewpoint["T"], np.float64)
    fmt = viewpoint.get("intrinsics_format", "ndc_isotropic")
    f = np.asarray(viewpoint["focal_length"], np.float64)
    p = np.asarray(viewpoint["principal_point"], np.float64)
    if fmt == "ndc_isotropic":
        sx = sy = min(H, W) / 2.0
    elif fmt == "ndc_norm_image_bounds":
        sx, sy = W / 2.0, H / 2.0
    else:
        raise ValueError(f"unknown intrinsics_format {fmt!r}")
    off = 0.5 if half_pixel else 0.0
    K = np.array([[f[0] * sx, 0, W / 2.0 - p[0] * sx - off],
                  [0, f[1] * sy, H / 2.0 - p[1] * sy - off],
                  [0, 0, 1.0]])
    w2c = np.eye(4)
    w2c[:3, :3] = FLIP @ (R.T if transpose else R)
    w2c[:3, 3] = FLIP @ T
    return w2c, K


def _reproj(xyz, uv, vis, K, w2c, frames):
    errs = []
    for t in frames:
        m = vis[t] & np.isfinite(xyz[t]).all(-1) & np.isfinite(uv[t]).all(-1)
        if m.sum() < 10:
            continue
        pc = xyz[t, m] @ w2c[t, :3, :3].T + w2c[t, :3, 3]
        ok = pc[:, 2] > 1e-6
        if ok.sum() < 10:
            continue
        p = pc[ok] @ K[t].T
        errs.append(np.median(np.linalg.norm(p[:, :2] / p[:, 2:3] - uv[t, m][ok], axis=-1)))
    return float(np.median(errs)) if errs else np.inf


# ----------------------------------------------------------------------------- trajectories
def _torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:                      # official DR files may pickle numpy objects
        return torch.load(path, map_location="cpu", weights_only=False)


def _get(d, keys, path):
    for k in keys:
        if k in d:
            v = d[k]
            return v.numpy() if hasattr(v, "numpy") else np.asarray(v)
    raise KeyError(f"none of {keys} in {path} (keys: {list(d)})")


def read_trajectories(base, frames, log=print):
    xyz, uv, vis = [], [], []
    for fr in frames:
        path = os.path.join(base, fr["trajectories"]["path"])
        d = _torch_load(path)
        xyz.append(_get(d, KEYS_3D, path)[..., :3].astype(np.float64))
        try:
            uv.append(_get(d, KEYS_2D, path)[..., :2].astype(np.float64))
        except KeyError:
            uv = None
        vis.append(_get(d, KEYS_VIS, path).astype(bool).reshape(-1))
    n = {a.shape[0] for a in xyz}
    if len(n) != 1:
        raise RuntimeError(f"number of tracks changes over frames: {sorted(n)}")
    return np.stack(xyz), (np.stack(uv) if uv else None), np.stack(vis)


# ----------------------------------------------------------------------------- loader
def load_sequence(index, name, max_frames=200, log=print):
    """Same output dict as pointodyssey.load_sequence."""
    frames = index.seqs[name]
    T = min(max_frames, len(frames)) if max_frames > 0 else len(frames)
    frames = frames[:T]
    base = index.base_dir(name)
    H, W = frames[0]["image"]["size"]

    xyz, uv, vis = read_trajectories(base, frames, log)
    valid = np.isfinite(xyz).all(-1)
    vis &= valid

    # camera convention: pick the variant that reprojects traj_2d best (expected: R^T, no offset)
    variants = [(tr, hp) for tr in (True, False) for hp in (False, True)]
    cams = {v: [opencv_camera(fr["viewpoint"], H, W, *v) for fr in frames] for v in variants}
    check = np.linspace(0, T - 1, min(8, T)).astype(int)
    best, reproj = (True, False), float("nan")
    if uv is not None:
        errs = {v: _reproj(xyz, uv, vis, np.stack([c[1] for c in cams[v]]),
                           np.stack([c[0] for c in cams[v]]), check) for v in variants}
        best = min(errs, key=errs.get)
        reproj = errs[best]
        if best != (True, False):
            log(f"[{name}] camera variant transpose={best[0]} half_pixel={best[1]} "
                f"({reproj:.2f}px; default {errs[(True, False)]:.2f}px)")
        if reproj > 3.0:
            log(f"[{name}] WARNING: median reprojection error {reproj:.2f}px -- check cameras")
    w2c = np.stack([c[0] for c in cams[best]])
    K = np.stack([c[1] for c in cams[best]])

    images = []
    for fr in frames:
        p = os.path.join(base, fr["image"]["path"])
        img = cv2.imread(p)
        if img is None:
            raise OSError(f"cannot read {p}")
        images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    images = np.stack(images)
    if images.shape[1:3] != (H, W):
        H, W = images.shape[1:3]
        log(f"[{name}] WARNING: image size {W}x{H} differs from the annotation")

    gt_cam0 = np.einsum("ij,tnj->tni", w2c[0, :3, :3], xyz) + w2c[0, :3, 3]
    return {"name": name, "images": images, "H": H, "W": W, "xyz": xyz, "vis": vis,
            "valid": valid, "K": K, "w2c": w2c, "gt_cam0": gt_cam0, "reproj_px": reproj}
