"""TAPVid-3D (ADT and other subsets) for the tracking evaluation: one <video>.npz per sequence, as written by
tapnet/tapvid3d (images_jpeg_bytes (T,), queries_xyt (N,3), tracks_XYZ (T,N,3) in metres in the camera frame
of EACH frame, visibility (T,N), fx_fy_cx_cy (4,); extrinsics_w2c (T,4,4) only in some releases).

Same output dict as pointodyssey.load_sequence.  World frame = camera of frame 0.
Cameras: extrinsics_w2c if the file has them; otherwise recovered from the ground truth itself -- for each frame
the rigid transform camera-t -> camera-0 fitted to all tracks by RANSAC (3-point Kabsch, 1 cm inliers, 200
iterations, refit on the inliers): the static scene (most tracks in ADT) defines it, moving objects are the
outliers.  The median inlier residual and inlier share are logged (residuals well under a centimetre and a
large inlier share mean the recovered cameras are exact up to the GT's own precision).
Check: the GT projected with K at each track's query frame vs queries_xyt (reproj_px, as the other loaders).
"""

import os

import cv2
import numpy as np


def list_sequences(root):
    return sorted(f[:-4] for f in os.listdir(root) if f.endswith(".npz"))


def kabsch(A, B):
    """R, t minimising |R A + t - B|"""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def robust_rigid(A, B, thr=0.01, iters=200, seed=0):
    """A, B (n,3) -> R, t (B ~ R A + t), inlier mask"""
    rng = np.random.default_rng(seed)
    n = len(A)
    best = None
    for _ in range(iters):
        s = rng.choice(n, 3, replace=False)
        if np.linalg.matrix_rank(A[s] - A[s].mean(0), tol=1e-6) < 2:
            continue
        R, t = kabsch(A[s], B[s])
        inl = np.linalg.norm(A @ R.T + t - B, axis=-1) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 3:
        best = np.ones(n, bool)
    R, t = kabsch(A[best], B[best])
    inl = np.linalg.norm(A @ R.T + t - B, axis=-1) < thr
    if inl.sum() >= 3:
        R, t = kabsch(A[inl], B[inl])
    return R, t, inl


def load_sequence(path, max_frames=300, log=print):
    name = os.path.basename(path)[:-4]
    z = np.load(path, allow_pickle=True)
    jp = z["images_jpeg_bytes"]
    T = min(max_frames, len(jp)) if max_frames > 0 else len(jp)
    P = z["tracks_XYZ"][:T].astype(np.float64)                       # camera-t coordinates
    vis = z["visibility"][:T].astype(bool)
    fx, fy, cx, cy = (float(v) for v in z["fx_fy_cx_cy"])
    K1 = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    K = np.repeat(K1[None], T, 0)
    valid = np.isfinite(P).all(-1)
    vis &= valid

    images = []
    for b in jp[:T]:
        img = cv2.imdecode(np.frombuffer(bytes(b), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"{name}: cannot decode a frame")
        images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    images = np.stack(images)
    H, W = images.shape[1:3]

    if "extrinsics_w2c" in z.files:
        E = z["extrinsics_w2c"][:T].astype(np.float64)
        c2w = np.linalg.inv(E)
        xyz = np.einsum("tij,tnj->tni", c2w[:, :3, :3], P) + c2w[:, None, :3, 3]
        w2c = E
        src = "extrinsics_w2c"
        res_med, inl_med = 0.0, 1.0
    else:                                                            # world = camera 0, from the GT tracks
        xyz = np.zeros_like(P)
        w2c = np.zeros((T, 4, 4))
        res, inls = [], []
        for t in range(T):
            m = valid[t] & valid[0]
            R, tt, inl = (np.eye(3), np.zeros(3), m[m]) if t == 0 else robust_rigid(P[t, m], P[0, m])
            xyz[t] = P[t] @ R.T + tt
            E = np.eye(4)
            E[:3, :3], E[:3, 3] = R.T, -R.T @ tt                    # world (camera 0) -> camera t
            w2c[t] = E
            if t > 0:
                r = np.linalg.norm(P[t, m] @ R.T + tt - P[0, m], axis=-1)
                res.append(np.median(r[inl]) if inl.any() else np.inf)
                inls.append(inl.mean())
        xyz[~valid] = np.nan
        src = "recovered from GT (RANSAC rigid fit)"
        res_med = float(np.median(res)) if res else 0.0
        inl_med = float(np.median(inls)) if inls else 1.0
        if res_med > 0.005 or inl_med < 0.5:
            log(f"[{name}] WARNING: camera recovery residual {1000 * res_med:.1f} mm, inliers {inl_med:.0%}")

    # convention check: GT at each track's query frame vs the query pixel
    q = z["queries_xyt"]
    tq = np.round(q[:, 2]).astype(int)
    ok = (tq < T) & valid[np.minimum(tq, T - 1), np.arange(len(tq))]
    reproj = float("nan")
    if ok.any():
        pc = P[tq[ok], np.nonzero(ok)[0]]
        uv = pc @ K1.T
        uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-9)
        reproj = float(np.median(np.linalg.norm(uv - q[ok, :2], axis=-1)))
        if reproj > 3.0:
            log(f"[{name}] WARNING: median reprojection error {reproj:.2f}px -- check conventions")
    log(f"[{name}] T={T} {W}x{H} tracks {P.shape[1]}, cameras: {src} (median residual {1000 * res_med:.2f} mm, "
        f"inliers {inl_med:.0%}), query reprojection {reproj:.2f}px")
    gt_cam0 = np.einsum("ij,tnj->tni", w2c[0, :3, :3], xyz) + w2c[0, :3, 3]
    return {"name": name, "images": images, "H": H, "W": W, "xyz": xyz, "vis": vis, "valid": valid, "K": K,
            "w2c": w2c, "gt_cam0": gt_cam0, "reproj_px": reproj}

