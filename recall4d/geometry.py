"""Small geometry helpers shared by the trackers (numpy only)."""
import numpy as np


def umeyama(src, dst, keep=0.85):
    """Sim(3) (c, R, t) with dst ~ c R src + t.  Trimmed: fit, keep the best `keep` fraction, refit."""
    def fit(a, b):
        ma, mb = a.mean(0), b.mean(0)
        A, B = a - ma, b - mb
        U, D, Vt = np.linalg.svd(B.T @ A / len(a))
        S = np.eye(3)
        if np.linalg.det(U) * np.linalg.det(Vt) < 0:
            S[2, 2] = -1
        R = U @ S @ Vt
        c = np.sum(D * np.diag(S)) / max((A ** 2).sum() / len(a), 1e-12)
        return c, R, mb - c * R @ ma
    c, R, t = fit(src, dst)
    r = np.linalg.norm(c * src @ R.T + t - dst, axis=-1)
    j = np.argsort(r)[:max(int(keep * len(r)), 10)]
    return fit(src[j], dst[j])


def apply_sim3(sim, x):
    """x (..., 3) -> c R x + t"""
    c, R, t = sim
    return c * x @ R.T + t


def project(x, R, c, K):
    """global points x (n, 3) into a camera (R camera-to-global, c centre, K): pixels (n, 2), depth (n,)"""
    xc = (x - c) @ R
    z = xc[:, 2]
    u = K[0, 0] * xc[:, 0] / np.maximum(z, 1e-9) + K[0, 2]
    v = K[1, 1] * xc[:, 1] / np.maximum(z, 1e-9) + K[1, 2]
    return np.stack([u, v], -1), z


def farthest_point_sampling(P, k):
    """indices of k points of P (n, 3): the one nearest the centroid first, then farthest-first"""
    sel = [int(np.argmin(np.linalg.norm(P - P.mean(0), axis=-1)))]
    d = np.linalg.norm(P - P[sel[0]], axis=-1)
    for _ in range(k - 1):
        sel.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(P - P[sel[-1]], axis=-1))
    return sel


# ---- Sim(3) as (c, R, t): x -> c R x + t (the convention of point4d.inference.sim3)
def sim3_apply(pts, c, R, t):
    return (c * (pts @ R.T)) + t


def sim3_invert(c, R, t):
    c_inv = 1.0 / max(c, 1e-12)
    R_inv = R.T
    return c_inv, R_inv, -c_inv * R_inv @ t


def sim3_compose(c1, R1, t1, c2, R2, t2):
    return c2 * c1, R2 @ R1, c2 * R2 @ t1 + t2


def in_view(x, R, c, K, hw, margin=0.0):
    """x (n, 3) global points; one camera (R camera-to-global, c centre, K, image (h, w)) -> (n,) bool"""
    xc = (x - c) @ R
    z = xc[:, 2]
    uvw = xc @ K.T
    u = uvw[:, 0] / np.maximum(z, 1e-9)
    v = uvw[:, 1] / np.maximum(z, 1e-9)
    h, w = hw
    return (z > 1e-6) & (u >= -margin) & (u <= w - 1 + margin) & (v >= -margin) & (v <= h - 1 + margin) \
        & np.isfinite(x).all(-1)
