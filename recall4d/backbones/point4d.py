"""Point4D (https://github.com/point-4d/Point4D) as a Recall4D backbone.

Point4D encodes a window of frames once; its decoder then answers 3D queries: "where is the point that is at
x in frame s, at frame t?".  Recall4D uses the released model unchanged, through the pieces its own
long-video tracker (point4d.inference.longtrack) is built from: the encoder, the decoder's key/value cache,
the query embedding and the decoder blocks.

This file only CALLS Point4D; install it yourself (``pip install -e .`` in its repository) and download its
weights (``point4d_final.pt``).  Point4D is MIT-licensed.
"""
import os

import numpy as np
import torch
from point4d.inference.geometry import alignment_grid, scene_scale, unproject_uv
from point4d.inference.longtrack import LongTrackConfig, _chunk_sim3, _preprocess, track_long_video
from point4d.loader import DEFAULT_CHECKPOINT, DEFAULT_CONFIG, load_model

from ..tracker import QueryBackbone


def _apply(T, x):
    return np.asarray(x) @ T[:3, :3].T + T[:3, 3]


class Window:
    """One encoded window.  "window coordinates" = camera frame of its first frame, in the units of its
    own predicted geometry."""

    def __init__(self, frames, H, W, scale, w2c, K, raw):
        self.frames, self.H, self.W, self.scale, self.w2c, self.K, self.raw = frames, H, W, scale, w2c, K, raw

    @property
    def L(self):
        return len(self.frames)

    def T0f(self, f):
        """4x4: camera f -> window coordinates"""
        return self.w2c[0] @ np.linalg.inv(self.w2c[f])


class Point4D(QueryBackbone):
    name = "point4d"

    def __init__(self, ckpt=None, config=None, image_hw=(294, 518), device="cuda", bf16=True, query_batch=20000):
        """ckpt: point4d_final.pt (default: checkpoints/point4d_final.pt in the Point4D repository);
        config: its model config (default: configs/point4d_vitg_3door.yaml there)."""
        self.device = torch.device(device)
        # relative paths: the working directory first, then the Point4D repository (its loader's rule)
        config = os.path.abspath(config) if config and os.path.exists(config) else (config or DEFAULT_CONFIG)
        ckpt = os.path.abspath(ckpt) if ckpt and os.path.exists(ckpt) else (ckpt or DEFAULT_CHECKPOINT)
        self.model = load_model(config, ckpt, device=self.device).eval()
        self.image_hw = tuple(image_hw)
        self.bf16 = bool(bf16) and self.device.type == "cuda"
        self.qb = query_batch

    # ------------------------------------------------------------------ the released chained tracker
    @torch.no_grad()
    def track_chained(self, images, uv, chunk=48, overlap=8):
        """Point4D's own long-video tracker (3D-query chaining), unchanged."""
        cfg = LongTrackConfig(chunk_size=chunk, overlap=overlap, image_hw=self.image_hw,
                                           bf16=self.bf16)
        traj, _ = track_long_video(self.model, images, np.asarray(uv, np.float32), cfg,
                                                device=self.device)
        return traj

    # ------------------------------------------------------------------ encoding
    @torch.no_grad()
    def encode(self, images, frames):
        dev = self.device
        imgs = _preprocess(np.asarray(images)[frames], self.image_hw).to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=self.bf16):
            cache = self.model.forward_backbone(imgs)
        agg = [a.float() for a in cache["aggregated_tokens_list"]]
        head = self.model.d4rt_head
        kv = head.compute_memory_kv_cache(agg, cache["patch_start_idx"], use_first_half=False)
        tt = None
        feats = cache.get("feats")
        if head.time_encoding_scheme == "time_token" and feats is not None and len(feats[-1]) >= 3:
            raw_tt = feats[-1][2].float()
            tt = raw_tt[:, :, raw_tt.shape[-1] // 2:]
        H, W = self.image_hw
        L = len(frames)
        pred = cache["predictions"]
        w2c = np.tile(np.eye(4, dtype=np.float64), (L, 1, 1))
        w2c[:, :3, :] = pred["extrinsics"][0].float().cpu().numpy()
        K = pred["intrinsics"][0].float().cpu().numpy().astype(np.float64)
        return Window(list(frames), H, W, scene_scale(cache), w2c, K,
                      {"cache": cache, "kv": kv, "tt": tt, "images": imgs.float()})

    def release(self, win):
        win.raw.clear()

    # ------------------------------------------------------------------ geometry
    def lift(self, win, f, uv):
        uv = np.asarray(uv, np.float32).reshape(-1, 2)
        if len(uv) == 0:
            return np.zeros((0, 3), np.float32)
        if len(uv) == 1:      # point4d's unproject_uv squeezes a single pixel to a scalar: lift a pair
            return self.lift(win, f, np.repeat(uv, 2, axis=0))[:1]
        pc = unproject_uv(win.raw["cache"], uv[:, 0], uv[:, 1], f, self.device)
        return _apply(win.T0f(f), pc)

    @torch.no_grad()
    def align(self, prev, nxt, ell, n_overlap, masks_prev=None, masks_next=None, n_points=1024, percentile=85.0):
        """Sim(3) prev -> nxt window coordinates from the depth of the shared frames (as Point4D does);
        pixels on instances (mask id != 0) are left out, so moving objects do not bias it."""
        grid = alignment_grid(prev.H, prev.W, n_points)
        gi = np.round(grid).astype(int)
        pk, pn = [], []
        for j in range(n_overlap):
            keep = np.ones(len(grid), bool)
            if masks_prev is not None:
                keep &= masks_prev[ell + j][gi[:, 1], gi[:, 0]] == 0
            if masks_next is not None:
                keep &= masks_next[j][gi[:, 1], gi[:, 0]] == 0
            if keep.sum() < 32:
                keep[:] = True
            g = grid[keep]
            pk.append(self.lift(prev, ell + j, g))
            pn.append(self.lift(nxt, j, g))
        return _chunk_sim3(np.concatenate(pk), np.concatenate(pn), percentile)

    # ------------------------------------------------------------------ features
    @torch.no_grad()
    def descriptors(self, win, f, uv):
        head = self.model.d4rt_head
        uv = torch.as_tensor(np.asarray(uv), dtype=torch.float32, device=self.device)
        uvn = (uv / torch.tensor([max(win.W - 1, 1), max(win.H - 1, 1)], device=self.device)).clamp(0, 1)
        fi = torch.full((1, len(uv)), int(f), device=self.device, dtype=torch.long)
        return head.retrieve_local_rgb(win.raw["images"], uvn[None], fi)[0]

    # ------------------------------------------------------------------ decoding
    @torch.no_grad()
    def decode(self, win, x0, s, desc, targets=None):
        head = self.model.d4rt_head
        dev = self.device
        n = len(x0)
        Ts0 = np.linalg.inv(win.T0f(s))
        # the decoder works in camera-s coordinates divided by the window's scale
        xs = torch.as_tensor(_apply(Ts0, x0) / win.scale, dtype=torch.float32, device=dev)
        tgt = torch.arange(s, win.L, device=dev) if targets is None else torch.as_tensor(list(targets), device=dev)
        Lt = len(tgt)
        xyz = xs[None].expand(Lt, n, 3).reshape(1, -1, 3)
        fidx = torch.stack(torch.broadcast_tensors(
            torch.tensor(s, device=dev), torch.tensor(s, device=dev), tgt[:, None], torch.tensor(s, device=dev)), -1)
        fidx = fidx.expand(Lt, n, 4).reshape(1, -1, 4)
        emb = desc[None].expand(Lt, n, desc.shape[-1]).reshape(1, -1, desc.shape[-1])
        kv = win.raw["kv"]
        out = []
        for i in range(0, xyz.shape[1], self.qb):
            sl = slice(i, i + self.qb)
            q = head.build_query_embed(win.raw["images"], xyz[:, sl], fidx[:, sl], uv=None,
                                       cam_tokens=kv["cam_tokens"], time_tokens=win.raw["tt"],
                                       cached_local_patch_emb=emb[:, sl])
            for bi, blk in enumerate(head.decoder_blocks):
                q = blk(q, None, kv_cache=kv["per_layer"][bi])
            pts = head.activate_head(head.fc(head.norm(q)))[0]
            out.append(pts[0])
        p = torch.cat(out).view(Lt, n, 3)
        pos = _apply(win.T0f(s), p.cpu().numpy().reshape(-1, 3) * win.scale).reshape(Lt, n, 3)
        return {"pos": pos}
