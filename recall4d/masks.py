"""Instance masks for the trackers.

A provider maps the global frame indices of one window to (L, H, W) int32 instance ids at the model
resolution, 0 = static scene.  Ids only need to be consistent within a call.
"""
import os

import cv2
import numpy as np

from .io import load_mask0


def _clean(ids, min_area):
    """instances smaller than min_area pixels become background"""
    if min_area <= 0:
        return ids
    out = ids.copy()
    for u in np.unique(ids):
        if u != 0 and (ids == u).sum() < min_area:
            out[ids == u] = 0
    return out


class ArrayMasks:
    """Masks precomputed by any segmenter (the paper: SAM 3.1, scripts/sam_masks.py).

    ids: (T, h, w) instance ids of every frame, or (h, w) of the first frame only (the other frames are then
    treated as static scene; only the window alignment, which leaves instance pixels out, is affected).
    """

    def __init__(self, ids, relabel=True, min_area=32, seed=0):
        ids = np.asarray(ids)
        self.first_only = ids.ndim == 2
        self.ids = ids[None] if self.first_only else ids
        self.relabel, self.min_area = relabel, min_area
        self.rng = np.random.default_rng(seed)

    def _frame(self, t):
        if t < len(self.ids):
            return self.ids[t]
        if self.first_only:
            return np.zeros_like(self.ids[0])
        raise IndexError(f"masks have {len(self.ids)} frames, frame {t} requested")

    def __call__(self, frames, hw):
        H, W = hw
        ids = np.stack([cv2.resize(self._frame(t).astype(np.float32), (W, H),
                                   interpolation=cv2.INTER_NEAREST).astype(np.int32) for t in frames])
        if self.relabel:
            uniq = [u for u in np.unique(ids) if u != 0]
            perm = self.rng.permutation(len(uniq)) + 1
            out = np.zeros_like(ids)
            for u, v in zip(uniq, perm):
                out[ids == u] = v
            ids = out
        return np.stack([_clean(f, self.min_area) for f in ids])


class NoMasks:
    """Everything is static scene."""
    def __call__(self, frames, hw):
        return np.zeros((len(frames),) + tuple(hw), np.int32)


def load_masks(path):
    """instance ids from disk: <path>/masks.npz or a .npz file with ``ids`` (T, h, w) or (h, w); a directory of
    <frame:05d>.npy; or a first-frame mask image / .npy (recall4d.io.load_mask0)"""
    if os.path.isdir(path):
        z = os.path.join(path, "masks.npz")
        if os.path.exists(z):
            return np.load(z)["ids"]
        files = sorted(f for f in os.listdir(path) if f.endswith(".npy"))
        if not files:
            raise FileNotFoundError(f"no masks.npz or .npy masks in {path}")
        return np.stack([np.load(os.path.join(path, f)) for f in files])
    if path.endswith(".npz"):
        return np.load(path)["ids"]
    return load_mask0(path)
