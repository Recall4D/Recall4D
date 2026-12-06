"""Recall4D, main implementation: on top of Point4D (and any other 3D-query backbone).

A *3D-query* backbone encodes a window of frames once and then decodes, for any 3D point given at a frame of
the window, where that point is at any other frame of the window (see ``QueryBackbone``).  Point4D tracks a
long video by chaining: the positions decoded at the start of the next window become the next queries, for
every point, in view or not.

Recall4D changes what is decoded:

* static points (queries outside the first-frame instance masks) get one persistent world estimate, the
  running mean of their observations.  In each window a static point is decoded only at ``keyframes``
  keyframes, and only if its estimate projects into the predicted camera there; every frame outputs the
  estimate.  A point that is out of view is not re-predicted: it is remembered.
* moving points: ``anchors_per_object`` anchors per first-frame instance are decoded at every frame and
  chained across windows as in Point4D; the object's query points follow them by distance skinning,
  x_i(t) = sum_j w_ij (x_i(s) - a_j(s) + a_j(t)), with Gaussian weights over the ``knn`` nearest anchors
  (sigma = 2 x the nearest distance), fixed at frame 0.

Nothing is trained and the backbone is not modified.  All trajectories are returned in the camera frame of
frame 0.  "window coordinates" below are the camera frame of a window's first frame, "global" that of
frame 0 of the video.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .geometry import in_view, sim3_apply, sim3_compose, sim3_invert
from .masks import ArrayMasks, NoMasks


@dataclass
class Recall4DConfig:
    chunk: int = 48                 # frames per window
    overlap: int = 8                # frames shared by consecutive windows
    anchors_per_object: int = 32
    keyframes: int = 4              # decodes of a static point per window
    knn: int = 6                    # anchors a moving point is skinned to
    lift_stride: int = 4            # pixel stride of the anchor candidates inside a mask
    min_mask_area: int = 48         # pixels (model resolution) for a first-frame instance to get anchors
    seed: int = 0


class QueryBackbone:
    """What Recall4D needs from a 3D-query backbone (see recall4d/backbones/point4d.py).

    encode(images, frames) -> window     object with .frames (global indices), .L, .H, .W, .K (L, 3, 3),
                                         .scale and .T0f(f) (4x4, camera f -> window coordinates)
    release(window)                      free it
    lift(window, f, uv) -> (n, 3)        pixels of local frame f -> window coordinates (predicted depth)
    align(prev, nxt, ell, n, masks_prev, masks_next) -> (c, R, t)
                                         Sim(3) from prev's to nxt's window coordinates, from the n frames
                                         they share (prev's local frames ell.., nxt's 0..); mask pixels != 0
                                         are left out
    descriptors(window, f, uv) -> (n, D) torch
                                         appearance descriptors of pixels, extracted once at frame 0
    decode(window, x0, s, desc, targets=None) -> {"pos": (Lt, n, 3)}
                                         points x0 (n, 3) at local frame s, window coordinates -> their
                                         positions at every frame s..L-1, or at the frames in ``targets``
    """


def fps(points, k, rng):
    """farthest point sampling: k indices of points (n, 3), random first point"""
    n = len(points)
    k = min(k, n)
    if k <= 0:
        return np.zeros(0, dtype=np.int64)
    idx = np.empty(k, dtype=np.int64)
    idx[0] = rng.integers(n)
    d = np.linalg.norm(points - points[idx[0]], axis=1)
    for i in range(1, k):
        idx[i] = int(np.argmax(d))
        d = np.minimum(d, np.linalg.norm(points - points[idx[i]], axis=1))
    return idx


def allocate_anchors(points, inst, K, k_min, rng, hard_min=3):
    """Anchor budget per instance, K_u = max(k_min, round(K |X_u| / |X|)), then farthest point sampling
    inside each instance.  With many instances the per-instance minimum shrinks to K // #instances (never
    below hard_min) instead of instances being dropped; only if even that does not fit are the smallest
    instances dropped."""
    ids, cnt = np.unique(inst, return_counts=True)
    k_min_eff = max(hard_min, min(k_min, K // max(len(ids), 1)))
    budget = np.maximum(np.minimum(k_min_eff, cnt), np.round(K * cnt / cnt.sum()).astype(int))
    budget = np.minimum(budget, cnt)
    while budget.sum() > K:                      # large instances give anchors back first
        j = int(np.argmax(budget))
        if budget[j] <= min(k_min_eff, cnt[j]):
            break
        budget[j] -= 1
    if budget.sum() > K:                         # too many instances even at hard_min
        order = np.argsort(-cnt)
        keep = np.zeros(len(ids), bool)
        tot = 0
        for j in order:
            if tot + budget[j] <= K:
                keep[j] = True
                tot += budget[j]
        budget[~keep] = 0
    out = []
    for u, b in zip(ids, budget):
        if b <= 0:
            continue
        m = np.where(inst == u)[0]
        out.append(m[fps(points[m], int(b), rng)])
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


def skin_weights(x_pts, x_anc, knn, eps):
    """Gaussian distance weights (nq, k) of points to their k nearest anchors (knn sorted by distance)"""
    d = np.linalg.norm(x_pts[:, None] - x_anc[knn], axis=-1)
    sig = np.maximum(d[:, :1], eps) * 2.0
    e = -(d / sig) ** 2
    e = np.exp(e - e.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


class _Group:
    """Queries that are decoded together: the static scene (is_static) or one moving object."""

    def __init__(self, is_static, anc_uv, a_rest, desc):
        self.is_static = is_static
        self.anc_uv, self.a_rest, self.desc = anc_uv, a_rest, desc   # what is decoded: positions at local frame 0
        self.extent = float(np.sqrt(((a_rest - a_rest.mean(0)) ** 2).sum(-1).mean())) + 1e-6
        self.q_idx = np.zeros(0, np.int64)                           # the queries of this group
        self.q_knn = self.q_w = self.x_rest = None
        self.point_mode = False                                      # every query is decoded itself
        self.pos = self.x_win = self.carry = None


class Recall4DTracker:
    def __init__(self, backbone, cfg=None):
        self.b = backbone
        self.cfg = cfg or Recall4DConfig()

    def _to_global(self, x):
        return sim3_apply(np.asarray(x), *self.acc_inv)

    def _to_window(self, x):
        return sim3_apply(np.asarray(x), *self.acc)

    # ------------------------------------------------------------------ frame 0
    def _pixels(self, mask, stride):
        v, u = np.nonzero(mask[::stride, ::stride])
        return np.stack([u * stride, v * stride], -1).astype(np.float32)

    def _new_anchors(self, win, m0, labels):
        """anchors on the lifted pixels of frame 0: {label: (uv (n, 2), x (n, 3))}"""
        cfg = self.cfg
        n = cfg.anchors_per_object
        n_obj = sum(1 for u in labels if u != 0)
        budget = max(n, n // 2 + n * n_obj)
        uvs, lab = [], []
        for u in labels:
            px = self._pixels(m0 == u, cfg.lift_stride)
            if len(px) < 2 * n:                                      # small object: denser candidates
                px = self._pixels(m0 == u, 1)
            if len(px) == 0:
                continue
            uvs.append(px)
            lab.append(np.full(len(px), u))
        if not uvs:
            return {}
        uv, lab = np.concatenate(uvs), np.concatenate(lab)
        x = self.b.lift(win, 0, uv)
        ok = np.isfinite(x).all(-1) & (np.linalg.norm(x, axis=-1) > 1e-6)
        uv, lab, x = uv[ok], lab[ok], x[ok]
        sel = allocate_anchors(x, lab, budget, n, self.rng)
        out = {}
        for u in np.unique(lab[sel]):
            m = sel[lab[sel] == u]
            if len(m) >= 3:
                out[int(u)] = (uv[m], x[m])
        return out

    def _attach(self, g, idx, qx, eps):
        """give queries idx to group g: their k nearest anchors and skinning weights"""
        if len(idx) == 0:
            return
        k = min(self.cfg.knn, len(g.a_rest))
        _, knn = cKDTree(g.a_rest).query(qx[idx], k=k)
        knn = np.asarray(knn).reshape(len(idx), k)
        w = skin_weights(qx[idx], g.a_rest, knn, eps)
        if len(g.q_idx):
            g.q_idx = np.concatenate([g.q_idx, idx])
            g.q_knn = np.concatenate([g.q_knn, knn])
            g.q_w = np.concatenate([g.q_w, w])
            g.x_rest = np.concatenate([g.x_rest, qx[idx]])
        else:
            g.q_idx, g.q_knn, g.q_w, g.x_rest = idx, knn, w, qx[idx]

    def _birth(self, win, masks, query_uv):
        cfg = self.cfg
        m0 = masks[0]
        labels = [int(u) for u in np.unique(m0) if u == 0 or (m0 == u).sum() >= cfg.min_mask_area]
        anchors = self._new_anchors(win, m0, labels)
        if not anchors:
            raise RuntimeError("no anchors could be placed on frame 0 (is the predicted depth valid?)")
        qx = self.b.lift(win, 0, query_uv)
        qi = np.clip(np.round(query_uv).astype(int), 0, [win.W - 1, win.H - 1])
        qlab = m0[qi[:, 1], qi[:, 0]]
        eps = 1e-6 * win.scale
        self.groups = []
        for u, (uv, x) in anchors.items():
            g = _Group(u == 0, uv, x, None)
            self.groups.append(g)
            self._attach(g, np.where(qlab == u)[0], qx, eps)
        # queries on instances that got no anchors (e.g. too small): to the object with the nearest anchor
        # if it is close, otherwise to the static scene
        owned = np.concatenate([g.q_idx for g in self.groups])
        orphan = np.setdiff1d(np.arange(len(query_uv)), owned)
        if len(orphan):
            bg = next((g for g in self.groups if g.is_static), None) or max(self.groups, key=lambda g: len(g.a_rest))
            objs = [g for g in self.groups if not g.is_static]
            by_group = {}
            for i in orphan:
                best, dbest = bg, np.inf
                if qlab[i] != 0:
                    for g in objs:
                        d = np.linalg.norm(g.a_rest - qx[i], axis=-1).min()
                        if d < dbest and d < 0.5 * g.extent:
                            best, dbest = g, d
                by_group.setdefault(id(best), (best, []))[1].append(i)
            for g, idx in by_group.values():
                self._attach(g, np.asarray(idx), qx, eps)
        self.n_anchors = {"objects": sum(not g.is_static for g in self.groups),
                          "anchors": int(sum(len(g.a_rest) for g in self.groups if not g.is_static))}
        self.groups = [g for g in self.groups if len(g.q_idx)]         # a group without queries has no output
        # the static scene is not skinned to anchors: every static query is decoded itself
        self.static = None
        for g in self.groups:
            if g.is_static:
                idx = g.q_idx
                g.a_rest, g.anc_uv = qx[idx].copy(), query_uv[idx]
                g.x_rest, g.point_mode = qx[idx].copy(), True
                self.static = g
                self.est = np.zeros((len(idx), 3))
                self.cnt = np.zeros(len(idx))
            g.desc = self.b.descriptors(win, 0, g.anc_uv)
        self._hw = (win.H, win.W)

    # ------------------------------------------------------------------ per window
    def _write(self, win, k, l, q, pts):
        """output of queries q at local frame l; blended over the frames shared with the previous window"""
        t = win.frames[l]
        cur = self.traj[t, q]
        new = np.isnan(cur[:, 0])
        if k == 0:
            self.traj[t, q] = pts
            return
        w = min(l / max(self.cfg.overlap - 1, 1), 1.0)
        self.traj[t, q] = np.where(new[:, None], pts, (1 - w) * cur + w * pts)

    def _decode_object(self, g, win, k):
        """anchors decoded at every frame; the object's queries skinned to them"""
        g.pos = self.b.decode(win, g.a_rest, 0, g.desc)["pos"]                   # (L, n_anchor, 3)
        if len(g.q_idx):
            off = g.x_rest[:, None] - g.a_rest[g.q_knn]                           # (nq, k, 3)
            x = np.stack([(g.q_w[..., None] * (off + g.pos[l][g.q_knn])).sum(1) for l in range(win.L)])
            for l in range(win.L):
                self._write(win, k, l, g.q_idx, self._to_global(x[l]))
            g.x_win = x

    def _decode_static(self, g, win, k):
        """persistent state: decode at the keyframes where the estimate is in view, output the estimate"""
        cfg = self.cfg
        stride = cfg.chunk - cfg.overlap
        # keyframes among this window's own frames: after the overlap with the previous window, before the
        # start of the next one (the whole rest of the window for the last one); never the query frame
        lo = 0 if k == 0 else cfg.overlap
        hi = win.L if win.frames[-1] == self._T - 1 else min(stride, win.L)
        lo = max(lo, 1)
        hi = max(hi, lo + 1)
        nk = min(cfg.keyframes, hi - lo)
        kfs = sorted(set(int(lo + (i + 0.5) * (hi - lo) / nk) for i in range(nk)))
        n = len(g.a_rest)
        first = k == 0 and self.cnt.sum() == 0
        obs = np.zeros((len(kfs), n), bool)
        for j, l in enumerate(kfs):
            if first:
                obs[j] = True                                                     # queries are visible in frame 0
            else:
                t = win.frames[l]
                obs[j] = in_view(self.est, self.cam_R[t], self.cam_c[t], self.cam_K[t], self._hw)
        if first:
            self.est = self._to_global(g.a_rest)                                  # the lifted queries
        dec = obs.any(0)
        self.n_decoded += int(dec.sum()) * len(kfs)
        self.n_skipped += n * win.L - int(dec.sum()) * len(kfs)
        if dec.any():
            idx = np.nonzero(dec)[0]
            pos = self.b.decode(win, g.a_rest[idx], 0, g.desc[idx], targets=kfs)["pos"]
            xg = np.stack([self._to_global(pos[j]) for j in range(len(kfs))])     # (nk, m, 3)
            m = obs[:, dec]
            ssum = np.where(m[..., None], xg, 0.0).sum(0)
            scnt = m.sum(0)
            fst = self.cnt[idx] == 0                                              # the lifted query is replaced
            self.est[idx] = np.where(fst[:, None], 0.0, self.est[idx] * self.cnt[idx, None])
            self.est[idx] = (self.est[idx] + ssum) / np.maximum(self.cnt[idx] + scnt, 1)[:, None]
            self.cnt[idx] += scnt
        g.pos = np.broadcast_to(self._to_window(self.est)[None], (win.L, n, 3)).copy()
        for l in range(win.L):
            self._write(win, k, l, g.q_idx, self._to_global(g.pos[l]))
        g.x_win = g.pos

    # ------------------------------------------------------------------ main
    def run(self, images, query_uv, masks=None):
        """images (T, H, W, 3) uint8; query_uv (N, 2) pixels of frame 0 at the backbone's input resolution;
        masks: a provider (recall4d.masks), None = everything static.
        Returns a dict: tracks (T, N, 3) in the camera frame of frame 0, static (N,) bool, cams, work."""
        cfg = self.cfg
        images = np.asarray(images)
        query_uv = np.asarray(query_uv)
        T, N = len(images), len(query_uv)
        if T < 2:
            raise ValueError("need at least two frames")
        masks = masks or NoMasks()
        stride = cfg.chunk - cfg.overlap
        n_win = int(np.ceil((T - cfg.chunk) / stride)) + 1 if T > cfg.chunk else 1
        wins = [list(range(k * stride, min(k * stride + cfg.chunk, T))) for k in range(n_win)]
        self._T = T
        self.rng = np.random.default_rng(cfg.seed)
        self.traj = np.full((T, N, 3), np.nan)
        self.acc = (1.0, np.eye(3), np.zeros(3))                                  # global -> window
        self.acc_inv = sim3_invert(*self.acc)
        self.cam_R = np.tile(np.eye(3), (T, 1, 1))
        self.cam_c = np.zeros((T, 3))
        self.cam_K = np.zeros((T, 3, 3))
        have_cam = np.zeros(T, bool)
        self.n_decoded = self.n_skipped = self.n_decoded_obj = 0
        prev = prev_masks = None

        for k, frames in enumerate(wins):
            win = self.b.encode(images, frames)
            m = masks(frames, (win.H, win.W))
            if k == 0:
                self._birth(win, m, query_uv)
            else:
                n_ov = min(prev.L - stride, win.L)
                loc = self.b.align(prev, win, stride, n_ov, prev_masks, m)
                self.acc = sim3_compose(*self.acc, *loc)
                self.acc_inv = sim3_invert(*self.acc)
                for g in self.groups:                                             # hand-over
                    a_prev, xq_prev = g.carry
                    g.a_rest = sim3_apply(a_prev, *loc)
                    if xq_prev is not None:
                        g.x_rest = sim3_apply(xq_prev, *loc)
                self.b.release(prev)
            c_inv, R_inv, t_inv = self.acc_inv
            for ell, t in enumerate(frames):                                      # a frame keeps its first camera
                if not have_cam[t]:
                    T0 = win.T0f(ell)
                    self.cam_R[t] = R_inv @ T0[:3, :3]
                    self.cam_c[t] = sim3_apply(T0[None, :3, 3], c_inv, R_inv, t_inv)[0]
                    self.cam_K[t] = win.K[ell]
                    have_cam[t] = True
            for g in self.groups:
                if g is self.static:
                    self._decode_static(g, win, k)
                else:
                    self.n_decoded_obj += len(g.a_rest) * win.L
                    self._decode_object(g, win, k)
            if k < n_win - 1:                                                     # what the next window starts from
                for g in self.groups:
                    g.carry = (g.pos[stride], g.x_win[stride] if len(g.q_idx) else None)
                prev, prev_masks = win, m
            else:
                self.b.release(win)

        static = np.zeros(N, bool)
        if self.static is not None:
            static[self.static.q_idx] = True
        return {"tracks": self.traj.astype(np.float32), "static": static,
                "cams": {"R": self.cam_R, "c": self.cam_c, "K": self.cam_K, "hw": self._hw},
                "stats": {"windows": n_win, **self.n_anchors,
                          "static": int(static.sum()), "moving": int((~static).sum()),
                          "decoded_static": self.n_decoded, "skipped_static": self.n_skipped,
                          "decoded_anchors": self.n_decoded_obj}}


def to_model_pixels(xy, H0, W0, image_hw):
    """pixels of the original frames -> pixels of the (h, w) image the backbone sees (plain resize, pixel
    centres)"""
    h, w = image_hw
    xy = np.asarray(xy, np.float64)
    return np.stack([(xy[:, 0] + 0.5) * w / W0 - 0.5, (xy[:, 1] + 0.5) * h / H0 - 0.5], -1).astype(np.float32)


def track(backbone, images, queries_xy, masks=None, cfg=None, use_recall=True):
    """Track pixels of frame 0 through a long video with a 3D-query backbone.

    backbone      a QueryBackbone (recall4d.backbones.point4d.Point4D)
    images        (T, H, W, 3) uint8
    queries_xy    (n, 2) pixels (x, y) of frame 0 at the original resolution
    masks         instance ids, 0 = static scene: (T, h', w') for every frame or (h', w') for frame 0 (any
                  resolution), or a provider (recall4d.masks); None: every point is static.  Only with use_recall.
    use_recall    False: the backbone's own chained tracker (every point re-predicted in every window)
    Returns a dict: tracks (T, n, 3) float32 in the camera frame of frame 0, static (n,) bool, stats.
    """
    cfg = cfg or Recall4DConfig()
    images = np.asarray(images)
    uv = to_model_pixels(queries_xy, images.shape[1], images.shape[2], backbone.image_hw)
    if not use_recall:
        traj = backbone.track_chained(images, uv, cfg.chunk, cfg.overlap)
        return {"tracks": np.asarray(traj, np.float32), "static": np.zeros(len(uv), bool), "stats": {}}
    if masks is not None and not callable(masks):
        masks = ArrayMasks(masks)
    out = Recall4DTracker(backbone, cfg).run(images, uv, masks)
    return {k: out[k] for k in ("tracks", "static", "stats", "cams")}
