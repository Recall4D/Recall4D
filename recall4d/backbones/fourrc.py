"""4RC (Luo et al., ICML 2026, https://github.com/Luo-Yihang/4RC) as a Recall4D backbone.

4RC encodes a window once and decodes, for a query frame, the 3D position of every pixel of that frame at
every frame of the window ("track_multi"), together with each frame's pointmap ("pts") and camera
("extrinsic" camera-to-world, "intrinsic").  It accepts several query frames in one forward pass
(track_query_idx = list); the selection hand-off uses this, so a window costs one forward pass.

This file only CALLS 4RC; it contains no 4RC code.  Install 4RC yourself (``pip install -e .`` in its
repository) and follow its licence (S-Lab License 1.0, non-commercial).

Preprocessing reproduces 4RC's own ``arc.dust3r.utils.image.load_images`` for frames already in memory:
long side resized to ``size`` (512), then a centre crop to multiples of the 14-pixel patch.
"""
import os

import numpy as np
import torch
from arc.dust3r.inference_multiview import inference
from arc.dust3r.utils.image import ImgNorm
from arc.models.arc.arc import Arc
from PIL import Image
from safetensors.torch import load_file

from ..dense import DenseBackbone


class FourRC(DenseBackbone):
    name = "4rc"

    def __init__(self, ckpt="Luo-Yihang/4RC", size=512, device="cuda"):
        """ckpt: a Hugging Face id (downloaded by 4RC), a local folder with config.json + model.safetensors,
        or a model.safetensors file."""
        ck = ckpt or ""
        ckdir = ck if os.path.isdir(ck) else os.path.dirname(ck)
        if not os.path.exists(ck):                         # a Hugging Face id
            self.model = Arc.from_pretrained(ck)
        elif os.path.isfile(os.path.join(ckdir, "config.json")):
            self.model = Arc.from_pretrained(ckdir)
        else:
            f = ck if os.path.isfile(ck) else os.path.join(ckdir, "model.safetensors")
            if not os.path.isfile(f):
                raise SystemExit(f"ckpt: no model.safetensors at {ck!r}")
            self.model = Arc()                             # the released model uses the default configuration
            res = self.model.load_state_dict(load_file(f), strict=False)
            if res.missing_keys or res.unexpected_keys:
                raise SystemExit("the checkpoint does not match Arc(): put the config.json of the Hugging Face "
                                 "repo Luo-Yihang/4RC next to model.safetensors")
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self._infer, self._norm = inference, ImgNorm
        self.size = int(size)
        self._imgs = self._geo = None

    def prepare(self, images):
        H0, W0 = images.shape[1:3]
        S, P = self.size, 14
        nw, nh = int(round(W0 * S / max(W0, H0))), int(round(H0 * S / max(W0, H0)))
        interp = Image.LANCZOS if max(W0, H0) > S else Image.BICUBIC
        cx, cy = nw // 2, nh // 2
        hw_, hh_ = ((2 * cx) // P) * P // 2, ((2 * cy) // P) * P // 2
        box = (cx - hw_, cy - hh_, cx + hw_, cy + hh_)
        self._geo = {"sx": nw / W0, "sy": nh / H0, "left": box[0], "top": box[1], "w": 2 * hw_, "h": 2 * hh_}
        self._imgs = [self._norm(Image.fromarray(im).resize((nw, nh), interp).crop(box))[None] for im in images]
        return self._geo

    def release(self):
        self._imgs = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @torch.no_grad()
    def passes(self, refs, frames):
        """ONE forward pass over ``frames`` decoding the tracks of all ``refs``"""
        q = [frames.index(r) for r in refs]
        h, w = self._geo["h"], self._geo["w"]
        views = [dict(img=self._imgs[g], true_shape=np.int32([[h, w]]), idx=i, instance=str(i),
                      track_query_idx=torch.tensor(q)) for i, g in enumerate(frames)]
        out = self._infer(views, self.model, self.device, dtype="bf16-mixed", verbose=False)
        preds = out["preds"]

        def arr(x, shape):
            x = x.float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
            return x.reshape((-1,) + shape)

        pts = np.stack([arr(p["pts"], (h, w, 3))[0] for p in preds]).astype(np.float64)          # (L, h, w, 3)
        c2w = np.stack([arr(p["extrinsic"], (4, 4))[0] for p in preds]).astype(np.float64)
        K = np.stack([arr(p["intrinsic"], (3, 3))[0] for p in preds]).astype(np.float64)
        tm = [arr(p["track_multi"], (h, w, 3)) for p in preds]                                   # (Q, h, w, 3) each
        R, c = c2w[:, :3, :3], c2w[:, :3, 3]
        depth = np.einsum("lhwk,lkj->lhwj", pts - c[:, None, None], R)[..., 2]
        res = []
        for k, qi in enumerate(q):
            ref_pts = pts[qi]
            res.append({"ref_pts": ref_pts, "flow": np.stack([t[k] for t in tm]).astype(np.float64) - ref_pts[None],
                        "pts": pts, "depth": depth, "R": R, "c": c, "K": K, "R_ref": R[qi], "c_ref": c[qi]})
        del out, preds
        return res, 1
