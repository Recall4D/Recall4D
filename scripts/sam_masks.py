"""Instance masks of the moving objects with SAM 3.1 (text prompts).  Run in the SAM 3 environment.

Every sequence is segmented with the SAM 3.1 video predictor, once per text prompt (movable categories), and the
instances are merged into one id map per frame:

    <out>/<seq>/masks.npz         ids (T, h, w) uint8, 0 = static scene, 1.. = instance (consistent over time)
    <out>/<seq>/info.json         objects per prompt, timing
    <out>/<seq>/vis_<frame>.jpg   overlays for a quick check (--vis)

This is what scripts/eval.py --masks and scripts/demo.py --mask read.  Nothing here uses ground truth.
Recall4D uses the first frame's masks to decide which queries are static; the other frames only keep moving
objects out of the window-to-window alignment (Point4D backbone).

    # a benchmark split
    python scripts/sam_masks.py --dataset pointodyssey --data <PointOdyssey>/test --max_frames 1000 \
        --ckpt <sam3.1_multiplex.pt> --out masks/po_test [--shard 0 --nshards 4]
    # your own video (a file or a directory of frames) -> <out>/<name>/masks.npz
    python scripts/sam_masks.py --video video.mp4 --ckpt <sam3.1_multiplex.pt> --out masks
"""
import argparse
import inspect
import json
import os
import shutil
import sys
import tempfile
import time

import cv2
import numpy as np
from sam3.model_builder import build_sam3_multiplex_video_predictor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recall4d.evaluation.datasets import get_dataset  # noqa: E402
from recall4d.io import IMG_EXT, load_frames  # noqa: E402

DEFAULT_PROMPTS = ["person", "animal", "robot"]


def write_frames(sources, tmp):
    """SAM 3 reads a folder of <index>.jpg.  JPEG files are linked and stored JPEG bytes written as they are
    (no re-encoding); other images are converted (quality 95)."""
    for t, src in enumerate(sources):
        dst = os.path.join(tmp, f"{t:05d}.jpg")
        if isinstance(src, bytes):
            with open(dst, "wb") as f:
                f.write(src)
        elif isinstance(src, np.ndarray):
            cv2.imwrite(dst, cv2.cvtColor(src, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        elif src.lower().endswith((".jpg", ".jpeg")):
            os.symlink(os.path.abspath(src), dst)
        else:
            cv2.imwrite(dst, cv2.imread(src), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return cv2.imread(os.path.join(tmp, "00000.jpg")).shape[:2]


def to_numpy(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def merge(per_prompt, T, hw):
    """per_prompt: list of {frame: (obj_ids, masks (n, h, w) bool, probs)} -> (T, h, w) uint8 ids.
    Instances keep one id over the whole video; where instances overlap the higher probability wins."""
    H, W = hw
    ids = np.zeros((T, H, W), np.uint8)
    best = np.zeros((T, H, W), np.float32)
    nxt, table = 1, {}
    for p, outs in enumerate(per_prompt):
        for t, (oid, masks, probs) in outs.items():
            for o, m, s in zip(oid, masks, probs):
                key = (p, int(o))
                if key not in table:
                    if nxt > 255:
                        continue
                    table[key] = nxt
                    nxt += 1
                if m.shape != (H, W):
                    m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
                take = m & (s > best[t])
                ids[t][take] = table[key]
                best[t][take] = s
    return ids, len(table)


def run_prompt(pred, frames, text, T, hw, max_restarts=20):
    """Detect and track one text prompt over the video.  SAM 3.1 occasionally fails inside its tracker; then the
    frames so far are kept and SAM restarts on a fresh session right after the failing frame (the object ids of
    the new segment are new)."""
    outs, start, seg, restarts = {}, 0, 0, 0
    while start < T:
        sid = pred.handle_request(dict(type="start_session", resource_path=frames,
                                       offload_video_to_cpu=True))["session_id"]
        last, done = start - 1, False
        try:
            pred.handle_request(dict(type="add_prompt", session_id=sid, frame_index=start, text=text))
            for r in pred.handle_stream_request(dict(type="propagate_in_video", session_id=sid,
                                                     propagation_direction="forward", start_frame_index=start)):
                t = int(r["frame_index"])
                if t >= T or t < start:
                    continue
                last = max(last, t)
                o = r["outputs"]
                oid = to_numpy(o["out_obj_ids"]).reshape(-1).astype(np.int64) + 100000 * seg
                masks = to_numpy(o["out_binary_masks"]).astype(bool)
                probs = to_numpy(o.get("out_probs", np.ones(len(oid)))).reshape(-1)
                if masks.ndim == 4:
                    masks = masks[:, 0]
                if len(masks) and masks.shape[1:] != tuple(hw):    # keep memory small: store at output size
                    masks = np.stack([cv2.resize(m.astype(np.uint8), (hw[1], hw[0]),
                                                 interpolation=cv2.INTER_NEAREST) for m in masks]).astype(bool)
                outs[t] = (oid, masks, probs if len(probs) == len(oid) else np.ones(len(oid)))
            done = True
        except Exception as e:                                       # noqa: BLE001
            restarts += 1
            print(f"   [{text}] SAM failed after frame {last} ({type(e).__name__}: {e}); "
                  f"restart #{restarts} at frame {max(last + 2, start + 1)}", flush=True)
        finally:
            try:
                pred.handle_request(dict(type="close_session", session_id=sid))
            except Exception:                                        # noqa: BLE001
                pass
        if done or restarts > max_restarts:
            break
        start = max(last + 2, start + 1)                             # skip the failing frame
        seg += 1
    return outs, restarts


def overlay(img, ids):
    rng = np.random.default_rng(1)
    col = rng.integers(60, 255, (256, 3)).astype(np.uint8)
    col[0] = 0
    m = cv2.resize(ids, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    out = img.copy()
    fg = m > 0
    out[fg] = (0.45 * img[fg] + 0.55 * col[m[fg]]).astype(np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=None, choices=["pointodyssey", "dynamic_replica", "tapvid3d"])
    ap.add_argument("--data", default=None, help="--dataset: its split directory")
    ap.add_argument("--anno", default=None, help="dynamic_replica: frame_annotations_<split>.jgz (default: searched)")
    ap.add_argument("--video", default=None, help="instead of --dataset: a video file or a directory of frames")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", required=True, help="sam3.1_multiplex.pt")
    ap.add_argument("--prompts", nargs="+", default=DEFAULT_PROMPTS)
    ap.add_argument("--max_frames", type=int, default=0, help="first frames to segment (0: all)")
    ap.add_argument("--max_side", type=int, default=640, help="saved mask resolution (longest side)")
    ap.add_argument("--max_objects", type=int, default=32, help="per prompt")
    ap.add_argument("--fa3", action="store_true", help="FlashAttention 3")
    ap.add_argument("--vis", type=int, default=4, help="overlay images per sequence (0: none)")
    ap.add_argument("--seqs", nargs="*", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    if bool(a.video) == bool(a.dataset and a.data):
        ap.error("give either --video or --dataset with --data")

    if a.video:
        name = os.path.splitext(os.path.basename(os.path.normpath(a.video)))[0]
        seqs = [name]

        def sources(_):
            if os.path.isdir(a.video):
                fs = sorted(f for f in os.listdir(a.video) if f.lower().endswith(IMG_EXT))
                return [os.path.join(a.video, f) for f in (fs[:a.max_frames] if a.max_frames > 0 else fs)]
            return list(load_frames(a.video, a.max_frames if a.max_frames > 0 else None))
    else:
        ds = get_dataset(a.dataset, a.data, a.anno)
        seqs = [s for s in ds.sequences() if not a.seqs or s in set(a.seqs)]

        def sources(n):
            return ds.frame_sources(n, a.max_frames if a.max_frames > 0 else None)

    pred = build_sam3_multiplex_video_predictor(checkpoint_path=a.ckpt, use_fa3=a.fa3,
                                                max_num_objects=a.max_objects, async_loading_frames=False)
    # sam3 (Oct 2026): start_session passes offload_state_to_cpu, which the multiplex model's init_state does
    # not accept -> drop the arguments it does not take
    _init = pred.model.init_state
    _ok = set(inspect.signature(_init).parameters)
    pred.model.init_state = lambda **kw: _init(**{k: v for k, v in kw.items() if k in _ok})

    for i, name in enumerate(seqs):
        od = os.path.join(a.out, name)
        if i % a.nshards != a.shard or os.path.exists(os.path.join(od, "info.json")):
            continue
        src = sources(name)
        T = len(src)
        tmp = tempfile.mkdtemp(prefix=f"sam31_{name}_")
        t0 = time.time()
        try:
            H0, W0 = write_frames(src, tmp)
            s = min(1.0, a.max_side / max(H0, W0))
            hw = (int(round(H0 * s)), int(round(W0 * s)))
            per_prompt, counts, restarts = [], {}, {}
            for text in a.prompts:
                outs, restarts[text] = run_prompt(pred, tmp, text, T, hw)
                per_prompt.append(outs)
                counts[text] = int(len({int(o) for v in outs.values() for o in v[0]}))
            ids, n = merge(per_prompt, T, hw)
            os.makedirs(od, exist_ok=True)
            np.savez_compressed(os.path.join(od, "masks.npz"), ids=ids)
            if a.vis > 0:
                for t in np.linspace(0, T - 1, a.vis).astype(int):
                    img = cv2.imread(os.path.join(tmp, f"{t:05d}.jpg"))
                    cv2.imwrite(os.path.join(od, f"vis_{t:05d}.jpg"), overlay(img, ids[t]))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        fg = float((ids > 0).mean())
        info = {"T": T, "hw": hw, "prompts": a.prompts, "objects_per_prompt": counts, "instances": n,
                "sam_restarts": restarts, "frames_with_output": len(set().union(*[set(o) for o in per_prompt])),
                "foreground_frac": fg, "seconds": time.time() - t0}
        json.dump(info, open(os.path.join(od, "info.json"), "w"), indent=1)
        print(f"{name}: T={T} instances={n} {counts} fg={100 * fg:.1f}% {info['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
