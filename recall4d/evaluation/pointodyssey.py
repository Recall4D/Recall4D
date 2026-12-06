"""Read raw PointOdyssey sequences directly (no preprocessing / cache step).

Raw layout, one directory per sequence::

    <split>/<seq>/rgbs/rgb_00000.jpg     RGB frames
    <split>/<seq>/anno.npz               trajs_2d (T,N,2)  trajs_3d (T,N,3) world
                                         visibs (T,N)  valids (T,N)
                                         intrinsics (T,3,3)  extrinsics (T,4,4)

Only the first ``max_frames`` frames are needed for evaluation, but test sequences have
thousands of frames x tens of thousands of tracks, so ``anno.npz`` arrays are read as a
*prefix* (first rows only) instead of being loaded in full.
"""

import os
import zipfile

import cv2
import numpy as np


# ----------------------------------------------------------------------------- npz
def _read_npz_prefix(path, key, n_rows):
    """Read the first `n_rows` along axis 0 of array `key` stored in an .npz.

    Works for stored and deflated archives: zipfile decompresses as a stream, so we stop
    after the bytes we need.  Falls back to a full load for Fortran-ordered / object arrays.
    """
    with zipfile.ZipFile(path) as zf:
        name = key + ".npy"
        if name not in zf.namelist():
            return None
        with zf.open(name) as f:
            fmt = np.lib.format
            version = fmt.read_magic(f)
            if version == (1, 0):
                shape, fortran, dtype = fmt.read_array_header_1_0(f)
            elif version == (2, 0):
                shape, fortran, dtype = fmt.read_array_header_2_0(f)
            else:                                   # rare (utf-8 header): just load it
                return np.load(path, allow_pickle=True)[key][:n_rows]
            if fortran or dtype.hasobject or len(shape) == 0:
                return np.load(path, allow_pickle=True)[key][:n_rows]
            n = min(n_rows, shape[0])
            row = int(np.prod(shape[1:], dtype=np.int64)) if len(shape) > 1 else 1
            buf = f.read(n * row * dtype.itemsize)
            return np.frombuffer(buf, dtype=dtype).reshape((n,) + tuple(shape[1:])).copy()


def _list_frames(d):
    return sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".png")))


# ----------------------------------------------------------------------------- cameras
def _reproj_err(xyz, uv, vis, K, w2c, frames):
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
        p = p[:, :2] / p[:, 2:3]
        errs.append(np.median(np.linalg.norm(p - uv[t, m][ok], axis=-1)))
    return float(np.median(errs)) if errs else np.inf


# ----------------------------------------------------------------------------- loader
def list_sequences(root):
    return sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "anno.npz")))


def load_sequence(seq_dir, max_frames=200, log=print):
    """Load the first `max_frames` frames of one raw PointOdyssey sequence.

    Returns a dict with
        name, images (T,H,W,3) uint8 RGB, H, W
        xyz (T,N,3) GT world positions, vis (T,N), valid (T,N)
        K (T,3,3), w2c (T,4,4)
        gt_cam0 (T,N,3)  GT in frame-0 camera coordinates (the evaluation frame)
        reproj_px        median reprojection error used to verify the camera convention
    """
    name = os.path.basename(os.path.normpath(seq_dir))
    anno = os.path.join(seq_dir, "anno.npz")
    rgb_dir = os.path.join(seq_dir, "rgbs")
    rgbs = _list_frames(rgb_dir)
    T = min(max_frames, len(rgbs)) if max_frames > 0 else len(rgbs)

    xyz = _read_npz_prefix(anno, "trajs_3d", T).astype(np.float64)
    T = min(T, xyz.shape[0])
    xyz = xyz[:T]
    uv = _read_npz_prefix(anno, "trajs_2d", T)
    vis = _read_npz_prefix(anno, "visibs", T)
    valid = _read_npz_prefix(anno, "valids", T)
    vis = np.isfinite(xyz).all(-1) if vis is None else vis[:T].astype(bool)
    valid = np.ones_like(vis) if valid is None else valid[:T].astype(bool)
    valid &= np.isfinite(xyz).all(-1)
    vis &= valid

    K = _read_npz_prefix(anno, "intrinsics", T).astype(np.float64)
    K = np.repeat(K[None], T, 0) if K.ndim == 2 else K[:T]
    E = _read_npz_prefix(anno, "extrinsics", T).astype(np.float64)
    E = np.repeat(E[None], T, 0) if E.ndim == 2 else E[:T]
    if E.shape[-2:] == (3, 4):
        E = np.concatenate([E, np.tile([[[0, 0, 0, 1.0]]], (T, 1, 1))], 1)

    # PointOdyssey ships w2c extrinsics; verify against trajs_2d rather than trust it
    reproj = float("nan")
    if uv is not None:
        uv = uv[:T].astype(np.float64)
        check = np.linspace(0, T - 1, min(8, T)).astype(int)
        e_w2c = _reproj_err(xyz, uv, vis, K, E, check)
        e_c2w = _reproj_err(xyz, uv, vis, K, np.linalg.inv(E), check)
        if e_c2w < e_w2c:
            E = np.linalg.inv(E)
            log(f"[{name}] extrinsics look like c2w -> inverted")
        reproj = min(e_w2c, e_c2w)
        if reproj > 3.0:
            log(f"[{name}] WARNING: median reprojection error {reproj:.2f}px -- check cameras")
    w2c = E

    images = []
    for f in rgbs[:T]:
        img = cv2.imread(os.path.join(rgb_dir, f))
        if img is None:
            raise OSError(f"cannot read {os.path.join(rgb_dir, f)}")
        images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    images = np.stack(images)
    H, W = images.shape[1:3]

    gt_cam0 = np.einsum("ij,tnj->tni", w2c[0, :3, :3], xyz) + w2c[0, :3, 3]
    return {"name": name, "images": images, "H": H, "W": W, "xyz": xyz, "vis": vis,
            "valid": valid, "K": K, "w2c": w2c, "gt_cam0": gt_cam0, "reproj_px": reproj}


def gt_states(seq, idx):
    """(T,n) int8 GT state of tracks `idx`: 0 visible, 1 occluded (in view), 2 out of frame."""
    xyz, vis = seq["xyz"][:, idx], seq["vis"][:, idx]
    K, w2c, H, W = seq["K"], seq["w2c"], seq["H"], seq["W"]
    T, N = vis.shape
    st = np.full((T, N), 2, np.int8)
    for t in range(T):
        pc = xyz[t] @ w2c[t, :3, :3].T + w2c[t, :3, 3]
        uvw = pc @ K[t].T
        uv = uvw[:, :2] / np.maximum(uvw[:, 2:3], 1e-9)
        inb = (pc[:, 2] > 1e-6) & (uv[:, 0] >= 0) & (uv[:, 0] <= W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= H - 1)
        st[t, inb] = 1
        st[t, vis[t]] = 0
    return st
