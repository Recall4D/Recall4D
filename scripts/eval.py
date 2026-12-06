"""Long-video 3D tracking evaluation on PointOdyssey, Dynamic Replica and TAPVid-3D (the paper's protocol).

    # Point4D + Recall4D on the PointOdyssey test split, first 1,000 frames
    python scripts/eval.py --dataset pointodyssey --data <PointOdyssey>/test --max_frames 1000 \
        --backbone point4d --ckpt <point4d_final.pt> --masks <masks>/po_test --out results/po1000_recall4d
    # the backbone alone (its own chained tracker)
    python scripts/eval.py ... --no_recall --out results/po1000_point4d
    # several GPUs: one process per GPU with --shard i --nshards n, then
    python scripts/eval.py --merge results/po1000_recall4d [--ref results/po1000_point4d]

Protocol: queries are the ground-truth tracks visible in frame 0 (a uniform sample of --num_queries, static
and moving); predictions and ground truth are compared in the camera frame of frame 0 after one global median
scale per sequence; EPE / APD / SR as in recall4d/evaluation/metrics.py; EPE_dyn = EPE of the moving queries
with the scale of the whole run.  Time = wall clock of the tracker for one video (encoding, alignment,
decoding; CUDA synchronised) after a warm-up run; reading frames, the first-frame segmentation and the
metrics are not timed.

--masks: <dir>/<sequence>/masks.npz with ``ids`` (T, h, w), 0 = static scene (scripts/sam_masks.py).
One JSON per sequence is written to --out; finished sequences are skipped on re-run.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recall4d import DenseConfig, Recall4DConfig, Recall4DTracker, track_dense  # noqa: E402
from recall4d.backbones import KIND, build  # noqa: E402
from recall4d.evaluation.datasets import DATASETS, get_dataset  # noqa: E402
from recall4d.evaluation.metrics import track_metrics  # noqa: E402
from recall4d.evaluation.pointodyssey import gt_states  # noqa: E402
from recall4d.evaluation.queries import sample_queries, to_model_pixels  # noqa: E402
from recall4d.masks import ArrayMasks, load_masks  # noqa: E402

QUERY_HW = (294, 518)      # the pixel grid the query positions are defined on (single precision), as in the paper
KEYS = (("epe", "EPE"), ("apd", "APD"), ("survival", "SR"))


# ----------------------------------------------------------------------------- merge
def _load(d):
    rs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "seq_*.json")))]
    return {r["name"]: r for r in rs}


def merge(out_dir, ref_dir=None):
    res = _load(out_dir)
    if not res:
        raise SystemExit(f"no seq_*.json in {out_dir}")
    args = json.load(open(os.path.join(out_dir, "args.json"))) if os.path.exists(os.path.join(out_dir, "args.json")) else {}
    rows = list(res.values())
    mean = lambda rr, sub, k: float(np.nanmean([r["subsets"].get(sub, {}).get(k, np.nan) for r in rr]))  # noqa: E731
    lines = [f"{args.get('backbone', '?')}{'' if args.get('no_recall') else ' + Recall4D'} on {args.get('dataset', '?')}: "
             f"{len(rows)} sequences, {args.get('max_frames', '?')} frames, windows {args.get('chunk_size', '?')}/"
             f"{args.get('overlap', '?')}, {args.get('num_queries', '?')} queries", ""]
    summary = {k: mean(rows, "all", k) for k, _ in KEYS}
    summary["epe_dyn"] = mean(rows, "all_dyn", "epe")
    summary["epe_static"] = mean(rows, "all_static", "epe")
    summary["seconds_per_video"] = float(np.mean([r["seconds_track"] for r in rows]))
    summary["dynamic_share"] = float(np.mean([r["n_dynamic"] / max(r["n_queries"], 1) for r in rows]))
    lines += [f"{'EPE':>8}{'EPE_dyn':>9}{'APD':>8}{'SR':>8}{'Time(s)':>9}",
              f"{summary['epe']:8.3f}{summary['epe_dyn']:9.3f}{summary['apd']:8.3f}{summary['survival']:8.3f}"
              f"{summary['seconds_per_video']:9.1f}", ""]
    ref = _load(ref_dir) if ref_dir else {}
    common = [n for n in res if n in ref]
    comparison = None
    if ref_dir:
        if not common:
            lines += [f"--ref {ref_dir}: no common sequences", ""]
        else:
            a, b = [ref[n] for n in common], [res[n] for n in common]
            comparison = {"ref": ref_dir, "sequences": common,
                          **{f"ref_{k}": mean(a, "all", k) for k, _ in KEYS}, **{k: mean(b, "all", k) for k, _ in KEYS}}
            lines += [f"On the {len(common)} sequences both runs have (ref: {ref_dir})",
                      f"{'':<10}{'EPE':>8}{'APD':>8}{'SR':>8}{'Time(s)':>9}"]
            for lab, rr in (("ref", a), ("this run", b)):
                lines.append(f"{lab:<10}" + "".join(f"{mean(rr, 'all', k):8.3f}" for k, _ in KEYS)
                             + f"{np.mean([r['seconds_track'] for r in rr]):9.1f}")
            lines.append("")
    lines += [f"{'sequence':<30}{'T':>5}{'N':>6}{'dyn':>6}{'EPE':>8}{'APD':>8}{'SR':>8}{'time':>8}"
              + (f"{'EPE ref':>9}" if common else "")]
    for r in rows:
        s = r["subsets"]["all"]
        lines.append(f"{r['name'][:30]:<30}{r['T']:5d}{r['n_queries']:6d}{r['n_dynamic']:6d}{s['epe']:8.3f}{s['apd']:8.3f}"
                     f"{s['survival']:8.3f}{r['seconds_track']:8.1f}"
                     + (f"{ref[r['name']]['subsets']['all']['epe']:9.3f}" if r["name"] in ref else ""))
    text = "\n".join(lines)
    print(text)
    open(os.path.join(out_dir, "summary.txt"), "w").write(text + "\n")
    json.dump({"args": args, "summary": summary, "comparison": comparison, "per_sequence": rows},
              open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    print(f"\nsaved {os.path.join(out_dir, 'summary.txt')} and summary.json")


# ----------------------------------------------------------------------------- tracking
class Runner:
    """one backbone, with or without Recall4D; queries come in as QUERY_HW pixels (float32)"""

    def __init__(self, a):
        self.a, self.kind = a, KIND[a.backbone]
        kw = {k: v for k, v in (("ckpt", a.ckpt), ("repo", a.repo)) if v}
        if self.kind == "query":
            self.backbone = build(a.backbone, device=a.device, bf16=not a.no_bf16, image_hw=QUERY_HW,
                                  **({"config": a.config} if a.config else {}), **kw)
            self.cfg = Recall4DConfig(chunk=a.chunk_size, overlap=a.overlap, anchors_per_object=a.anchors_per_object,
                                   keyframes=a.keyframes, knn=a.knn, seed=a.seed)
        else:
            self.backbone = build(a.backbone, device=a.device, **kw)
            self.cfg = DenseConfig(chunk=a.chunk_size, overlap=a.overlap, anchors_per_object=a.anchors_per_object,
                                   keyframes=a.keyframes, knn=a.knn, seed=a.seed)

    def masks(self, name):
        if self.a.no_recall or self.a.masks == "none":
            return None
        return load_masks(os.path.join(self.a.masks, name))

    def track(self, images, uv_q, ids):
        """uv_q (n, 2) float32 pixels at QUERY_HW; ids: masks (T, h, w) or None -> (T, n, 3), stats"""
        a = self.a
        if self.kind == "query":
            if a.no_recall:
                return self.backbone.track_chained(images, uv_q, a.chunk_size, a.overlap), {}
            out = Recall4DTracker(self.backbone, self.cfg).run(images, uv_q, None if ids is None else ArrayMasks(ids))
            return out["tracks"], out["stats"]
        H0, W0 = images.shape[1:3]
        uv_q = uv_q.astype(np.float64)
        qxy = np.stack([(uv_q[:, 0] + 0.5) * W0 / QUERY_HW[1] - 0.5, (uv_q[:, 1] + 0.5) * H0 / QUERY_HW[0] - 0.5], -1)
        out = track_dense(self.backbone, images, qxy, mask0=None if ids is None else (ids[0] if ids.ndim == 3 else ids),
                    cfg=self.cfg, use_recall=not a.no_recall)
        return out["tracks"], out["stats"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--merge", default=None, help="only merge the per-sequence results in this directory")
    ap.add_argument("--ref", default=None, help="with --merge: another result directory to compare with")
    ap.add_argument("--dataset", default="pointodyssey", choices=sorted(DATASETS))
    ap.add_argument("--data", help="split directory (see recall4d/evaluation/datasets.py)")
    ap.add_argument("--anno", default=None, help="dynamic_replica: frame_annotations_<split>.jgz (default: searched)")
    ap.add_argument("--backbone", default="point4d", choices=["point4d", "4rc"])
    ap.add_argument("--ckpt", default=None, help="backbone weights")
    ap.add_argument("--config", default=None, help="point4d: model config (default: the released one)")
    ap.add_argument("--repo", default=None, help="path of the backbone's repository if it is not pip-installed")
    ap.add_argument("--no_recall", action="store_true", help="the backbone's chained tracker, without Recall4D")
    ap.add_argument("--masks", default="none", help="<dir>/<sequence>/masks.npz; none: every point is static")
    ap.add_argument("--out", required=False, default="results/run")
    ap.add_argument("--max_frames", type=int, default=200)
    ap.add_argument("--chunk_size", type=int, default=48)
    ap.add_argument("--overlap", type=int, default=8)
    ap.add_argument("--anchors_per_object", type=int, default=32)
    ap.add_argument("--keyframes", type=int, default=4)
    ap.add_argument("--knn", type=int, default=6)
    ap.add_argument("--num_queries", type=int, default=8192)
    ap.add_argument("--dyn_thresh", type=float, default=0.05, help="metres of motion for a track to count as dynamic")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seqs", nargs="*", default=None, help="only these sequences")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--save_traj", action="store_true", help="also save predictions and ground truth, <out>/traj/<seq>.npz")
    ap.add_argument("--no_bf16", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.merge:
        return merge(a.merge, a.ref)
    if not a.data:
        ap.error("--data is required")
    if a.masks != "none" and not os.path.isdir(a.masks):
        ap.error(f"--masks: no directory {a.masks}")
    os.makedirs(a.out, exist_ok=True)
    ds = get_dataset(a.dataset, a.data, a.anno)
    seqs = ds.sequences()
    if a.seqs:
        seqs = [s for s in seqs if s in set(a.seqs)]
    mine = [s for i, s in enumerate(seqs) if i % a.nshards == a.shard]
    todo = [s for s in mine if a.overwrite or not os.path.exists(os.path.join(a.out, f"seq_{s}.json"))]
    print(f"{a.backbone}{'' if a.no_recall else ' + Recall4D'} on {a.dataset}: {len(seqs)} sequences; shard "
          f"{a.shard}/{a.nshards}: {len(mine)}, to run: {len(todo)}", flush=True)
    if not todo:
        return merge(a.out) if a.nshards == 1 else None
    if a.masks == "none" and not a.no_recall:
        print("no --masks: every point is treated as static", flush=True)
    run = Runner(a)
    if a.shard == 0:
        json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    cuda = torch.cuda.is_available() and a.device.startswith("cuda")
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    warmed = False

    for name in todo:
        t0 = time.time()
        seq = ds.load(name, a.max_frames)
        images = seq["images"]
        T = len(images)
        q = sample_queries(seq, a.num_queries, a.dyn_thresh, a.seed)
        if q is None:
            print(f"{name}: no track visible in frame 0, skipped", flush=True)
            continue
        idx, uv, subsets, is_dyn = q
        pos = subsets["all"]
        uv_q = to_model_pixels(uv, seq["H"], seq["W"], QUERY_HW)[pos]
        ids = run.masks(name)
        if not warmed:               # CUDA context and allocator stay out of the timing
            L = min(T, a.chunk_size)
            run.track(images[:L], uv_q[:256], ids)
            sync()
            warmed = True
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        sync()
        t1 = time.perf_counter()
        pred, stats = run.track(images, uv_q, ids)
        sync()
        dt = time.perf_counter() - t1
        pred = np.asarray(pred, np.float32)
        gt, valid, states = seq["gt_cam0"][:, idx], seq["valid"][:, idx], gt_states(seq, idx)
        dm = np.asarray(is_dyn)[pos].astype(bool)
        r = {"name": name, "T": T, "H": seq["H"], "W": seq["W"], "n_queries": int(len(pos)), "n_dynamic": int(dm.sum()),
             "reproj_px": seq["reproj_px"], "seconds_track": dt, "seconds": time.time() - t0,
             "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else float("nan"),
             "gpu": torch.cuda.get_device_name() if cuda else "cpu", "stats": stats, "subsets": {}}
        r["subsets"]["all"] = track_metrics(pred, gt[:, pos], valid[:, pos], states[:, pos])
        sc = r["subsets"]["all"]["scale"]
        for lab, m in (("all_dyn", dm), ("all_static", ~dm)):
            if m.any():
                p = pos[m]
                r["subsets"][lab] = track_metrics(pred[:, m], gt[:, p], valid[:, p], states[:, p], scale=sc)
        json.dump(r, open(os.path.join(a.out, f"seq_{name}.json"), "w"), indent=1)
        if a.save_traj:
            os.makedirs(os.path.join(a.out, "traj"), exist_ok=True)
            np.savez_compressed(os.path.join(a.out, "traj", f"{name}.npz"), pred_all=pred, gt=gt[:, pos].astype(np.float32),
                                valid=valid[:, pos], states=states[:, pos], track_idx=idx[pos], query_uv=uv_q,
                                is_dynamic=dm)
        s = r["subsets"]["all"]
        print(f"{name} (T={T}, {len(pos)} queries, {int(dm.sum())} moving): EPE {s['epe']:.3f}  APD {s['apd']:.3f}  "
              f"SR {s['survival']:.3f}  time {dt:.1f}s", flush=True)
        if cuda:
            torch.cuda.empty_cache()
    if a.nshards == 1:
        merge(a.out)


if __name__ == "__main__":
    main()
