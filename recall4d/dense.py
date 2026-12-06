"""Recall4D on top of a dense feed-forward 4D backbone (4RC, Any4D, ...).

A *dense* backbone sees one window of frames per forward pass and predicts, for a reference frame of the
window, the 3D position of every reference pixel at every frame of the window, together with each frame's
own pointmap and camera (see ``DenseBackbone``).  Long videos are processed window by window:

``chain``     the plain chained tracker (the "w/o Recall4D" rows of the paper): windows of ``chunk`` frames
              overlapping by ``overlap``; at every window boundary each point is re-queried at the overlap
              frame where its projected depth agrees best with the predicted depth (selection hand-off);
              every pass is mapped into the camera frame of frame 0 by a trimmed Sim(3) on the overlap
              pointmaps.  Every point is re-predicted in every window -- including the ones that are out of
              view, which is where long-horizon error comes from.

``recall``    Recall4D (the "w/ Recall4D" rows):
              * static points (outside the first-frame instance masks) get one persistent world estimate,
                the running mean of their keyframe observations.  At ``keyframes`` keyframes among a
                window's new frames, a point is observed only if its estimate projects into the predicted
                camera and the depth predicted at that pixel agrees with the estimate's (it is visible, not
                occluded); every frame outputs the estimate.  A point that is out of view is never
                re-predicted: it is remembered.
              * moving points: ``anchors_per_object`` anchors per first-frame instance (farthest point
                sampling of the lifted mask pixels) are the only points the backbone tracks across windows;
                every other point of the object follows them by distance skinning,
                x_i(t) = x_i(0) + sum_j w_ij (a_j(t) - a_j(0)), with Gaussian weights over its ``knn``
                nearest same-instance anchors (sigma = 2 x the nearest distance), fixed at frame 0.
              Nothing is trained and the backbone is not modified.

All trajectories are returned in the camera frame of frame 0.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import apply_sim3, farthest_point_sampling, project, umeyama


@dataclass
class DenseConfig:
    chunk: int = 48                 # frames per forward pass
    overlap: int = 8                # frames shared by consecutive windows
    handoff: str = "selection"      # "selection" | "first" (always re-query at the first overlap frame)
    # Recall4D
    anchors_per_object: int = 32
    keyframes: int = 4              # state updates per window
    knn: int = 6                    # anchors a moving point is skinned to
    depth_tol: float = 0.1          # relative depth agreement for a keyframe observation
    seed: int = 0


class DenseBackbone:
    """What Recall4D needs from a dense backbone.

    prepare(images) -> geo
        images (T, H0, W0, 3) uint8.  Runs the backbone's own preprocessing and keeps the result.  ``geo``
        maps original pixels to model-input pixels: u_in = (u + 0.5) * sx - 0.5 - left (same for v with sy,
        top), and gives the input size ``w``, ``h``.
    passes(refs, frames) -> (list of pass dicts, number of forward passes run)
        One pass per reference frame in ``refs`` (global frame indices, all in ``frames``), over the window
        ``frames``.  A pass dict holds numpy float64 arrays in the pass's own world frame:
            ref_pts (h, w, 3)     pointmap of the reference frame
            flow    (L, h, w, 3)  displacement of every reference pixel at each window frame,
                                  so its 3D position at frame j is ref_pts + flow[j]
            pts     (L, h, w, 3)  each frame's own pointmap
            depth   (L, h, w)     each frame's depth
            R (L, 3, 3), c (L, 3) camera-to-world rotation and centre of each frame;  K (L, 3, 3)
            R_ref (3, 3), c_ref (3,)  the reference frame's camera
    release()
        Free what prepare() kept.
    """
    name = "dense"

    def prepare(self, images):
        raise NotImplementedError

    def passes(self, refs, frames):
        raise NotImplementedError

    def release(self):
        pass


def to_input_pixels(xy, geo):
    """original pixels (n, 2) -> model-input pixels (n, 2)"""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    return np.stack([(xy[:, 0] + 0.5) * geo["sx"] - 0.5 - geo["left"],
                     (xy[:, 1] + 0.5) * geo["sy"] - 0.5 - geo["top"]], -1)


def windows(T, chunk, overlap):
    stride = chunk - overlap
    n = int(np.ceil((T - chunk) / stride)) + 1 if T > chunk else 1
    return [list(range(k * stride, min(k * stride + chunk, T))) for k in range(n)]


def chain(backbone, geo, uv, T, cfg, hook=None, first_pass=None):
    """Chained tracking of the frame-0 pixels uv (n, 2, model-input pixels).

    Returns traj (T, n, 3) in the camera frame of frame 0 and statistics.  ``hook(k, frames, new, main_pass,
    sim)`` is called after the main pass of every window (``new``: the window's frames not shared with the
    previous one).  ``first_pass``: the already computed pass of the first window (reference frame 0)."""
    ov = cfg.overlap
    h, w = geo["h"], geo["w"]
    N = len(uv)
    chunks = windows(T, cfg.chunk, ov)
    traj = np.full((T, N, 3), np.nan)
    geo_f = {}      # frame -> (global pointmap (h/4, w/4, 3), R, centre, K, depth (h, w)) of the latest main pass
    n_pass, n_sel = 0, np.zeros(max(ov, 1), int)

    def read(pass_, sim, px, frames_idx):
        """3D of reference pixels px (n, 2) at the pass frames frames_idx, in global coordinates"""
        iu = np.clip(np.round(px[:, 0]).astype(int), 0, w - 1)
        iv = np.clip(np.round(px[:, 1]).astype(int), 0, h - 1)
        base = pass_["ref_pts"][iv, iu]
        return np.stack([apply_sim3(sim, base + pass_["flow"][j][iv, iu]) for j in frames_idx])

    def store_geo(pass_, sim, frames):
        c_, R_, _ = sim
        for j, f in enumerate(frames):
            geo_f[f] = (apply_sim3(sim, pass_["pts"][j][::4, ::4].reshape(-1, 3)), R_ @ pass_["R"][j],
                        apply_sim3(sim, pass_["c"][j][None])[0], pass_["K"][j], c_ * pass_["depth"][j])

    def align(pass_, frames, overlap_frames):
        """Sim(3) pass world -> global from the pointmaps of the overlap frames"""
        src, dst = [], []
        for f in overlap_frames:
            j = frames.index(f)
            s = pass_["pts"][j][::4, ::4].reshape(-1, 3)
            d = geo_f[f][0]
            ok = np.isfinite(s).all(-1) & np.isfinite(d).all(-1)
            src.append(s[ok])
            dst.append(d[ok])
        return umeyama(np.concatenate(src), np.concatenate(dst))

    for k, frames in enumerate(chunks):
        if k == 0:
            if first_pass is not None:
                p = first_pass
            else:
                (p,), nf = backbone.passes([frames[0]], frames)
                n_pass += nf
            # global frame = the camera of frame 0 (the reference view of this pass)
            R0, c0 = p["R_ref"], p["c_ref"]
            sim = (1.0, R0.T, -R0.T @ c0)
            if N:
                traj[frames] = read(p, sim, uv, range(len(frames)))
            store_geo(p, sim, frames)
            if hook:
                hook(k, frames, frames, p, sim)
            continue
        O = [f for f in frames if f in geo_f][:ov]          # overlap with the previous window
        new = [f for f in frames if f not in O]
        # hand-off: per point, the overlap frame where its projected depth agrees best with the predicted depth
        err = np.full((len(O), N), np.inf)
        pix = np.zeros((len(O), N, 2))
        for i, f in enumerate(O):
            _, R_, cc, K_, D_ = geo_f[f]
            pix[i], z = project(traj[f], R_, cc, K_)
            pu, pv = pix[i, :, 0], pix[i, :, 1]
            inside = (z > 1e-6) & (pu >= 0) & (pu <= w - 1) & (pv >= 0) & (pv <= h - 1) & np.isfinite(z)
            zm = D_[np.clip(np.round(pv).astype(int), 0, h - 1), np.clip(np.round(pu).astype(int), 0, w - 1)]
            err[i, inside] = np.abs(z[inside] - zm[inside]) / np.maximum(zm[inside], 1e-6)
        if cfg.handoff == "first" or N == 0:
            sel = np.zeros(N, int)
        else:
            sel = np.where(np.isfinite(err).any(0), np.argmin(err, 0), 0)      # all outside: first frame
        n_sel[:len(O)] += np.bincount(sel, minlength=len(O))[:len(O)]
        px_sel = np.stack([np.clip(pix[sel, np.arange(N), 0], 0, w - 1),
                           np.clip(pix[sel, np.arange(N), 1], 0, h - 1)], -1)
        # passes: the main one (reference = first overlap frame; its geometry serves the next window) and one
        # per other overlap frame chosen by some point
        used = [i for i in range(1, len(O)) if (sel == i).any()]
        ps, nf = backbone.passes([O[0]] + [O[i] for i in used], frames)
        n_pass += nf
        sims = [align(p_, frames, O) for p_ in ps]
        main, sim_main = ps[0], sims[0]
        jn = [frames.index(f) for f in new]
        for i in [0] + used:
            m = sel == i
            if not m.any():
                continue
            pi = 0 if i == 0 else 1 + used.index(i)
            if new:
                traj[np.array(new)[:, None], np.nonzero(m)[0][None]] = read(ps[pi], sims[pi], px_sel[m], jn)
        store_geo(main, sim_main, frames)
        if hook:
            hook(k, frames, new, main, sim_main)
        for f in [f for f in list(geo_f) if f < frames[-ov]]:   # keep only the next overlap
            geo_f.pop(f)
    stats = {"passes": n_pass, **{f"handoff_frame{i}": int(n) for i, n in enumerate(n_sel) if n}}
    return traj, stats


def recall(backbone, geo, uv, T, ids0, cfg):
    """Recall4D for the frame-0 pixels uv (n, 2, model-input pixels).

    ids0 (H0, W0) int: instance ids of frame 0 at the ORIGINAL resolution, 0 = static scene.
    Returns traj (T, n, 3) in the camera frame of frame 0, statistics, and static (n,) bool."""
    h, w = geo["h"], geo["w"]
    H0, W0 = ids0.shape
    N = len(uv)
    # instance of every query (looked up at its original pixel)
    qu = np.clip(np.round((uv[:, 0] + 0.5 + geo["left"]) / geo["sx"] - 0.5).astype(int), 0, W0 - 1)
    qv = np.clip(np.round((uv[:, 1] + 0.5 + geo["top"]) / geo["sy"] - 0.5).astype(int), 0, H0 - 1)
    inst = ids0[qv, qu]
    # the mask on the model-input grid (anchors are picked among the instance pixels)
    gu, gv = np.meshgrid(np.arange(w), np.arange(h))
    ou = np.clip(np.round((gu + 0.5 + geo["left"]) / geo["sx"] - 0.5).astype(int), 0, W0 - 1)
    ov_ = np.clip(np.round((gv + 0.5 + geo["top"]) / geo["sy"] - 0.5).astype(int), 0, H0 - 1)
    grid_ids = ids0[ov_, ou]
    insts = [int(u) for u in np.unique(inst) if u != 0]
    out_traj = np.full((T, N, 3), np.nan)
    anchors_uv, anchors_inst = [], []
    # anchors are picked on the frame-0 pointmap: the first pass (reference frame 0) is run here and handed
    # to the chain, which would run exactly the same pass first
    (p0,), nf0 = backbone.passes([0], list(range(min(cfg.chunk, T))))
    R0, c0 = p0["R_ref"], p0["c_ref"]
    sim0 = (1.0, R0.T, -R0.T @ c0)
    lift = apply_sim3(sim0, p0["ref_pts"].reshape(-1, 3)).reshape(h, w, 3)      # frame-0 pointmap, global
    iu = np.clip(np.round(uv[:, 0]).astype(int), 0, w - 1)
    iv = np.clip(np.round(uv[:, 1]).astype(int), 0, h - 1)
    x0 = lift[iv, iu]                                                           # lifted queries
    rng = np.random.default_rng(cfg.seed)
    for u in insts:
        pv, pu = np.nonzero(grid_ids == u)
        if len(pu) == 0:
            continue
        P = lift[pv, pu]
        if len(P) > 5000:
            j = rng.choice(len(P), 5000, replace=False)
            P, pu, pv = P[j], pu[j], pv[j]
        sel = farthest_point_sampling(P, min(cfg.anchors_per_object, len(P)))
        anchors_uv.append(np.stack([pu[sel], pv[sel]], -1).astype(np.float64))
        anchors_inst += [u] * len(sel)
    anchors_uv = np.concatenate(anchors_uv) if anchors_uv else np.zeros((0, 2))
    anchors_inst = np.array(anchors_inst, int)
    # static set: outside the first-frame masks; queries of an instance that got no anchor (it lies outside
    # the cropped model input) are treated as static too
    static = (inst == 0) | ~np.isin(inst, anchors_inst)
    sidx = np.nonzero(static)[0]
    est = x0[sidx].copy()
    cnt = np.zeros(len(sidx))
    stats = {"n_obs": 0, "n_rej_depth": 0, "n_out": 0}

    def hook(k, frames, new, p, sim):
        """state update at the keyframes of this window's new frames (frame 0 is the query frame)"""
        nonlocal est
        cand = [f for f in new if f != 0]
        if cand and len(sidx):
            nk = min(cfg.keyframes, len(cand))
            kfs = sorted(set(cand[int((i + 0.5) * len(cand) / nk)] for i in range(nk)))
            c_, Rs, _ = sim
            ssum = np.zeros_like(est)
            scnt = np.zeros(len(est))
            for f in kfs:
                j = frames.index(f)
                Rg, cg, K_ = Rs @ p["R"][j], apply_sim3(sim, p["c"][j][None])[0], p["K"][j]
                puv, z = project(est, Rg, cg, K_)
                pu, pv = puv[:, 0], puv[:, 1]
                inside = (z > 1e-6) & (pu >= 0) & (pu <= w - 1) & (pv >= 0) & (pv <= h - 1)
                iu_ = np.clip(np.round(pu).astype(int), 0, w - 1)
                iv_ = np.clip(np.round(pv).astype(int), 0, h - 1)
                obs = apply_sim3(sim, p["pts"][j][iv_, iu_])                   # the backbone's point at that pixel
                zo = ((obs - cg) @ Rg)[:, 2]
                agree = np.abs(z - zo) < cfg.depth_tol * np.maximum(zo, 1e-6)
                ok = inside & agree & np.isfinite(obs).all(-1)
                stats["n_obs"] += int(ok.sum())
                stats["n_rej_depth"] += int((inside & ~agree).sum())
                stats["n_out"] += int((~inside).sum())
                ssum[ok] += obs[ok]
                scnt[ok] += 1
            upd = scnt > 0
            first = upd & (cnt == 0)                                           # the lifted query is replaced
            est[upd] = np.where(first[upd, None], 0.0, est[upd] * cnt[upd, None])
            est[upd] = (est[upd] + ssum[upd]) / (cnt[upd] + scnt[upd])[:, None]
            cnt[:] = cnt + scnt
        out = frames if k == 0 else new
        out_traj[np.ix_(out, sidx)] = np.broadcast_to(est[None], (len(out), len(sidx), 3))

    # chain the anchors only (their passes also give the geometry of every window to the hook)
    a_traj, cstats = chain(backbone, geo, anchors_uv, T, cfg, hook=hook, first_pass=p0)
    cstats["passes"] += nf0
    mov = np.nonzero(~static)[0]
    if len(mov):
        a0 = a_traj[0]
        for u in np.unique(inst[mov]):
            qi = mov[inst[mov] == u]
            aj = np.nonzero(anchors_inst == u)[0]
            if len(aj) == 0:
                continue
            kk = min(cfg.knn, len(aj))
            D = np.linalg.norm(x0[qi][:, None] - a0[aj][None], axis=-1)        # (n, A)
            nn = np.argsort(D, 1)[:, :kk]
            dn = np.take_along_axis(D, nn, 1)
            sig = 2 * np.maximum(dn[:, :1], 1e-6)
            wgt = np.exp(-(dn / sig) ** 2)
            wgt /= wgt.sum(1, keepdims=True)
            disp = a_traj[:, aj] - a0[aj][None]                                 # (T, A, 3)
            out_traj[:, qi] = x0[qi][None] + np.einsum("nk,tnkc->tnc", wgt, disp[:, nn])
    stats.update(cstats)
    stats.update({"anchors": int(len(anchors_uv)), "static": int(len(sidx)), "moving": int(len(mov))})
    return out_traj, stats, static


def track(backbone, images, queries_xy, mask0=None, cfg=None, use_recall=True):
    """Track pixels of frame 0 through a long video.

    backbone      a DenseBackbone (e.g. recall4d.backbones.fourrc.FourRC)
    images        (T, H, W, 3) uint8
    queries_xy    (n, 2) pixels (x, y) of frame 0 at the original resolution
    mask0         (h', w') int instance ids of frame 0 (any resolution; 0 = static scene), e.g. from SAM;
                  None: every point is static.  Only used with use_recall.
    use_recall    False: the plain chained tracker (every point re-predicted in every window)
    Returns a dict: tracks (T, n, 3) float32 in the camera frame of frame 0, static (n,) bool, stats.
    """
    cfg = cfg or DenseConfig()
    images = np.asarray(images)
    T, H0, W0 = images.shape[:3]
    geo = backbone.prepare(images)
    try:
        uv = to_input_pixels(queries_xy, geo)
        if use_recall:
            if mask0 is None:
                ids0 = np.zeros((H0, W0), np.int32)
            else:
                ids0 = cv2.resize(np.asarray(mask0).astype(np.int32), (W0, H0), interpolation=cv2.INTER_NEAREST)
            traj, stats, static = recall(backbone, geo, uv, T, ids0, cfg)
        else:
            traj, stats = chain(backbone, geo, uv, T, cfg)
            static = np.zeros(len(uv), bool)
    finally:
        backbone.release()
    return {"tracks": traj.astype(np.float32), "static": static, "stats": stats}
