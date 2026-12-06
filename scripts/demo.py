"""Track a grid of frame-0 pixels through a long video, with or without Recall4D.

    python scripts/demo.py --input video.mp4 --backbone point4d --ckpt point4d_final.pt --mask masks/video
    python scripts/demo.py --input frames_dir/ --backbone 4rc --mask mask0.png
    python scripts/demo.py --input video.mp4 --backbone point4d --ckpt point4d_final.pt --no_recall   # backbone alone

--mask: instance ids of the moving objects (0 = static scene), from any segmenter (the paper uses SAM 3.1 with
text prompts, scripts/sam_masks.py).  Either the output folder of sam_masks.py / a masks.npz with ``ids``
(T, h, w), or a mask of the FIRST frame only (image or .npy, see recall4d.io.load_mask0).  The first frame
decides which queries are static; with the Point4D backbone the masks of the other frames additionally keep
moving objects out of the window-to-window alignment.  Without --mask every point is treated as static.
Writes <out>: tracks (T, N, 3) in the camera frame of frame 0, queries_xy (N, 2), static (N,) and the settings.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recall4d import DenseConfig, Recall4DConfig, track, track_dense  # noqa: E402
from recall4d.backbones import KIND, build  # noqa: E402
from recall4d.io import grid_queries, load_frames  # noqa: E402
from recall4d.masks import load_masks  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="video file or directory of frames")
    ap.add_argument("--backbone", default="point4d", choices=["point4d", "4rc"])
    ap.add_argument("--ckpt", default=None, help="backbone weights (default: the backbone's released ones)")
    ap.add_argument("--repo", default=None, help="path of the backbone's repository if it is not pip-installed")
    ap.add_argument("--mask", default=None, help="masks of the moving objects (see above)")
    ap.add_argument("--no_recall", action="store_true", help="the backbone's chained tracker (every point re-predicted)")
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--frame_stride", type=int, default=1)
    ap.add_argument("--query_stride", type=int, default=16, help="grid spacing of the queries on frame 0 (pixels)")
    ap.add_argument("--chunk_size", type=int, default=48)
    ap.add_argument("--overlap", type=int, default=8)
    ap.add_argument("--anchors_per_object", type=int, default=32)
    ap.add_argument("--keyframes", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="outputs/tracks.npz")
    a = ap.parse_args()

    images = load_frames(a.input, a.max_frames, a.frame_stride)
    T, H, W = images.shape[:3]
    queries = grid_queries(H, W, a.query_stride)
    ids = load_masks(a.mask) if a.mask else None
    if ids is not None and ids.ndim == 3:
        ids = ids[::a.frame_stride][:T]
        if len(ids) < T:
            raise SystemExit(f"--mask has {len(ids)} frames, the video {T}")
    if ids is None and not a.no_recall:
        print("[demo] no --mask: every point is treated as static")
    kw = {k: v for k, v in (("ckpt", a.ckpt), ("repo", a.repo)) if v}
    backbone = build(a.backbone, device=a.device, **kw)
    print(f"[demo] {T} frames {W}x{H}, {len(queries)} queries, backbone {a.backbone}, "
          f"{'chained (no Recall4D)' if a.no_recall else 'Recall4D'}")
    common = dict(chunk=a.chunk_size, overlap=a.overlap, anchors_per_object=a.anchors_per_object, keyframes=a.keyframes)
    t0 = time.perf_counter()
    if KIND[a.backbone] == "query":
        out = track(backbone, images, queries, masks=ids, cfg=Recall4DConfig(**common), use_recall=not a.no_recall)
    else:
        mask0 = None if ids is None else (ids[0] if ids.ndim == 3 else ids)
        out = track_dense(backbone, images, queries, mask0=mask0, cfg=DenseConfig(**common), use_recall=not a.no_recall)
    dt = time.perf_counter() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, tracks=out["tracks"], queries_xy=queries, static=out["static"],
                        meta=json.dumps({**vars(a), "stats": out["stats"], "seconds": dt, "hw": [H, W]}))
    print(f"[demo] {dt:.1f} s ({T / dt:.1f} FPS); {int(out['static'].sum())} static / "
          f"{int((~out['static']).sum())} moving queries; stats {out['stats']}")
    print(f"[demo] -> {a.out}")


if __name__ == "__main__":
    main()
