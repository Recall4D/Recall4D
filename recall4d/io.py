"""Reading videos, frames and first-frame masks."""
import os

import cv2
import numpy as np

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def load_frames(path, max_frames=None, stride=1):
    """a video file or a directory of images -> (T, H, W, 3) uint8 RGB"""
    frames = []
    if os.path.isdir(path):
        files = sorted(f for f in os.listdir(path) if f.lower().endswith(IMG_EXT))[::stride]
        for f in files[:max_frames]:
            frames.append(cv2.cvtColor(cv2.imread(os.path.join(path, f)), cv2.COLOR_BGR2RGB))
    else:
        cap = cv2.VideoCapture(path)
        i = 0
        while max_frames is None or len(frames) < max_frames:
            ok, img = cap.read()
            if not ok:
                break
            if i % stride == 0:
                frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            i += 1
    if not frames:
        raise SystemExit(f"no frames read from {path}")
    return np.stack(frames)


def load_mask0(path):
    """instance ids of frame 0 (H, W) int32, 0 = static scene.
    .npz with ``ids`` (T, H, W) or (H, W); .npy (H, W); or an image: every distinct non-black colour / grey
    value is one instance (a binary mask is a single instance)."""
    if path.endswith(".npz"):
        ids = np.load(path)["ids"]
        return np.asarray(ids[0] if ids.ndim == 3 else ids, np.int32)
    if path.endswith(".npy"):
        return np.asarray(np.load(path), np.int32)
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise SystemExit(f"cannot read mask {path}")
    if img.ndim == 3:
        code = img[..., 0].astype(np.int64) * 65536 + img[..., 1].astype(np.int64) * 256 + img[..., 2]
    else:
        code = img.astype(np.int64)
    ids = np.zeros(code.shape, np.int32)
    for i, c in enumerate(c for c in np.unique(code) if c != 0):
        ids[code == c] = i + 1
    return ids


def grid_queries(H, W, stride):
    """pixels (x, y) of a regular grid on frame 0"""
    v, u = np.mgrid[stride // 2:H:stride, stride // 2:W:stride]
    return np.stack([u.ravel(), v.ravel()], -1).astype(np.float64)
