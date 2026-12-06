"""Long-video 4D tracking metrics (the protocol of the Point4D paper).

* Prediction and ground truth are compared in the camera frame of frame 0.
* One global median scale per sequence:
      s = median ||p_gt|| / median ||p_pred||  over all GT-valid (point, frame) pairs.
* EPE   mean ||s * p_pred - p_gt|| over GT-valid (point, frame) pairs.
* APD   mean over delta in {0.1, 0.3, 0.5, 1.0} m of the fraction of pairs with error < delta.
* SR    survival rate: for each delta a point fails at the first valid frame whose error exceeds delta;
        SR = mean over points of (frames survived / T), averaged over the four deltas.
"""

import numpy as np

THRESH = (0.1, 0.3, 0.5, 1.0)


def median_scale(pred, gt, ok):
    return float(np.median(np.linalg.norm(gt[ok], axis=-1)) /
                 max(np.median(np.linalg.norm(pred[ok], axis=-1)), 1e-8))


def track_metrics(pred, gt, valid, states=None, thresholds=THRESH, scale=None):
    """pred, gt: (T, N, 3) in frame-0 camera coords; valid: (T, N) bool.
    states: optional (T, N) int8, 0 visible / 1 occluded / 2 out of frame.
    scale: use this global scale instead of the median one (scoring a subset of a run with
    the scale of the whole run)."""
    pred, gt = np.asarray(pred, np.float64), np.asarray(gt, np.float64)
    ok = valid & np.isfinite(pred).all(-1) & np.isfinite(gt).all(-1)
    T, N = ok.shape
    s = median_scale(pred, gt, ok) if scale is None else float(scale)
    err = np.linalg.norm(pred * s - gt, axis=-1)
    e = err[ok]

    out = {"epe": float(e.mean()),
           "apd": float(np.mean([(e < d).mean() for d in thresholds])),
           "scale": s, "n_queries": int(N), "n_pairs": int(ok.sum())}
    surv = []
    for d in thresholds:
        fail = ok & (err > d)
        first = np.where(fail.any(0), fail.argmax(0), T)       # 0-based index of first failure
        sd = float(np.mean(first / T))
        surv.append(sd)
        out[f"apd@{d}"] = float((e < d).mean())
        out[f"survival@{d}"] = sd
    out["survival"] = float(np.mean(surv))

    if states is not None:
        for name, code in (("vis", 0), ("occ", 1), ("oof", 2)):
            m = ok & (states == code)
            out[f"epe_{name}"] = float(err[m].mean()) if m.any() else float("nan")
            out[f"frac_{name}"] = float(m.sum() / max(ok.sum(), 1))
    return out
