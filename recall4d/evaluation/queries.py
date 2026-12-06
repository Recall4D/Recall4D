"""Query selection for the long-video tracking evaluation.

Queries are ground-truth tracks that are visible in frame 0.  `all` (the set every table of the paper uses) is
a uniform sample of them, static and moving alike; `dynamic` (moving tracks only) and `balanced` (half moving,
half static) are sampled as well, so that the random stream, and with it the `all` sample, is the same as in
the paper's runs.

A track is dynamic if its world position moves more than `dyn_thresh` metres from its frame-0 position within
the evaluated frames.
"""

import zlib

import numpy as np


def frame0_candidates(seq):
    """Tracks that are visible, valid and in front of / inside the image in frame 0."""
    xyz0, w2c0, K0 = seq["xyz"][0], seq["w2c"][0], seq["K"][0]
    pc = xyz0 @ w2c0[:3, :3].T + w2c0[:3, 3]
    uvw = pc @ K0.T
    uv = uvw[:, :2] / np.maximum(uvw[:, 2:3], 1e-9)
    H, W = seq["H"], seq["W"]
    inb = (pc[:, 2] > 1e-6) & (uv[:, 0] >= 0) & (uv[:, 0] <= W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= H - 1)
    return np.nonzero(seq["vis"][0] & seq["valid"][0] & inb)[0], uv


def dynamic_tracks(seq, idx, dyn_thresh=0.05):
    xyz, valid = seq["xyz"][:, idx], seq["valid"][:, idx]
    disp = np.linalg.norm(np.where(valid[..., None], xyz - xyz[:1], 0.0), axis=-1).max(0)
    return disp > dyn_thresh


def seq_rng(name, seed=0):
    """Per-sequence RNG: identical queries whatever the sharding / sequence order."""
    return np.random.default_rng([seed, zlib.crc32(name.encode())])


def sample_queries(seq, num_queries=8192, dyn_thresh=0.05, seed=0):
    """Returns (track_idx (M,), uv_orig (M,2) frame-0 pixels at the original resolution,
    subsets: {name: positions into track_idx}, is_dynamic (M,))."""
    rng = seq_rng(seq["name"], seed)
    cand, uv_all = frame0_candidates(seq)
    if len(cand) == 0:
        return None
    dyn = dynamic_tracks(seq, cand, dyn_thresh)
    c_dyn, c_sta = cand[dyn], cand[~dyn]

    def pick(pool, n):
        return np.sort(rng.choice(pool, min(n, len(pool)), replace=False)) if len(pool) else np.zeros(0, int)

    s_all = pick(cand, num_queries)
    s_dyn = pick(c_dyn, num_queries)
    n_bd = min(len(s_dyn), num_queries // 2)
    s_bal_dyn = s_dyn[np.sort(rng.choice(len(s_dyn), n_bd, replace=False))] if n_bd else np.zeros(0, int)
    s_bal_sta = pick(c_sta, num_queries - n_bd)
    s_bal = np.sort(np.concatenate([s_bal_dyn, s_bal_sta]))

    union = np.unique(np.concatenate([s_all, s_dyn, s_bal]))
    pos = {k: np.searchsorted(union, v) for k, v in
           (("all", s_all), ("balanced", s_bal), ("dynamic", s_dyn)) if len(v)}
    is_dyn = np.isin(union, c_dyn)
    return union.astype(int), uv_all[union].astype(np.float64), pos, is_dyn


def to_model_pixels(uv, H0, W0, image_hw):
    """Original-resolution pixels -> pixels of the (h, w) image fed to the model
    (pixel centres, plain resize)."""
    h, w = image_hw
    return np.stack([(uv[:, 0] + 0.5) * w / W0 - 0.5,
                     (uv[:, 1] + 0.5) * h / H0 - 0.5], -1).astype(np.float32)
