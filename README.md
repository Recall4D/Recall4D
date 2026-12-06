<h1 align="center">
Recall4D: Forgetting, Not Misalignment,<br>
Limits Long-Horizon Feed-Forward 4D Reconstruction
</h1>

<p align="center">
  <strong><a href="https://www.linkedin.com/in/tianle-lyu">Tianle Lyu</a></strong><br>
  Carnegie Mellon University
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.33655"><img src="https://img.shields.io/badge/arXiv-2611.33655-b31b1b?style=plastic&logo=arxiv" alt="arXiv"></a>
  <a href="https://kincin.github.io/Recall4D/"><img src="https://img.shields.io/badge/Project%20Page-Recall4D-2675d8?style=plastic" alt="Project Page"></a>
</p>

<p align="center">
  <img src="assets/teaser.png" width="100%">
</p>

## Overview

Feed-forward 4D trackers process a long video window by window and re-predict every point in every window, including points that are out of view. These re-predictions are guesses, and their error is what grows with video length. We call this forgetting, and show that it limits long-horizon tracking far more than the misalignment between windows does. Recall4D remembers instead of re-predicting:

- A **static** point keeps one persistent world estimate, updated only where the point is visible.
- A **moving** object is carried by a few **anchors**, the only points the backbone tracks across windows; the object's other points follow them by distance skinning.

**Contents:** [Quick Start](#quick-start) · [Test](#test-on-your-own-video) · [Evaluation](#evaluation) · [Other Backbones](#applying-recall4d-to-another-backbone-4rc) · [Citation](#citation) · [Acknowledgements](#acknowledgements)

## Quick Start
```bash
git clone https://github.com/Recall4D/Recall4D
cd Recall4D
conda create -n recall4d python=3.11 -y && conda activate recall4d
pip install -e .
```
Then install the backbone you want to use (PyTorch for your CUDA version first):

```bash
# Point4D (main backbone)
git clone https://github.com/point-4d/Point4D && pip install -e Point4D

# Optional: 4RC, as a second backbone
git clone https://github.com/Luo-Yihang/4RC
pip install -r 4RC/requirements.txt && pip install -e 4RC
```
Download the Point4D weights `point4d_final.pt` from [minsikj/point4d](https://huggingface.co/minsikj/point4d). The 4RC weights ([Luo-Yihang/4RC](https://huggingface.co/Luo-Yihang/4RC)) are downloaded on first use; pass `--ckpt <folder>` to use a local copy.

The masks of the moving objects come from SAM 3.1. Install it in its own environment following the [SAM 3 repository](https://github.com/facebookresearch/sam3), and download the checkpoint `sam3.1_multiplex.pt` from [facebook/sam3.1](https://huggingface.co/facebook/sam3.1) (access has to be requested on Hugging Face).

## Test on your own video

Recall4D runs on any long video, either a video file or a folder of frames.

```bash
# 1. masks of the moving objects (SAM 3.1 environment) -> masks/video/masks.npz
python scripts/sam_masks.py --video video.mp4 --ckpt sam3.1_multiplex.pt --out masks

# 2. Recall4D on top of Point4D
python scripts/demo.py --input video.mp4 --backbone point4d --ckpt point4d_final.pt --mask masks/video

# the backbone alone, for comparison
python scripts/demo.py --input video.mp4 --backbone point4d --ckpt point4d_final.pt --no_recall \
    --out outputs/tracks_chained.npz
```

The masks mark the moving objects (0 = static scene, one id per object); the default text prompts are "person", "animal" and "robot" (`--prompts` to change them). Without `--mask`, every point is treated as static.

The result is saved to `outputs/tracks.npz`: `tracks` `(T, N, 3)` holds the 3D position of every query at every frame, in the camera frame of frame 0; `queries_xy` `(N, 2)` the query pixels of frame 0; `static` `(N,)` which queries are held in the persistent state.

## Evaluation

We mainly evaluate on three public datasets: [PointOdyssey](https://pointodyssey.com), [Dynamic Replica](https://dynamic-stereo.github.io), and the ADT minival split of [TAPVid-3D](https://tapvid3d.github.io).

### Step 1. Download the datasets

No preprocessing is needed; the loaders read the original releases.

```
<PointOdyssey>/test/<sequence>/rgbs/*.jpg, anno.npz
<DynamicReplica>/test/frame_annotations_test.jgz, <sequence>_source_left/...
<TAPVid3D>/adt/<clip>.npz        (the 50 minival clips only)
```

### Step 2. Segment the moving objects

Run SAM 3.1 once per dataset (in the SAM 3 environment). It writes `<out>/<sequence>/masks.npz`.

```bash
python scripts/sam_masks.py --dataset pointodyssey --data <PointOdyssey>/test --max_frames 2000 \
    --ckpt sam3.1_multiplex.pt --out masks/po_test
python scripts/sam_masks.py --dataset dynamic_replica --data <DynamicReplica>/test --max_frames 500 \
    --ckpt sam3.1_multiplex.pt --out masks/dr_test
python scripts/sam_masks.py --dataset tapvid3d --data <TAPVid3D>/adt --max_frames 300 \
    --ckpt sam3.1_multiplex.pt --out masks/adt
```

### Step 3. Run the evaluation

```bash
# PointOdyssey (--max_frames 200 / 500 / 1000 / 1500 / 2000)
python scripts/eval.py --dataset pointodyssey --data <PointOdyssey>/test --max_frames 1000 \
    --backbone point4d --ckpt point4d_final.pt --masks masks/po_test --out results/po1000_recall4d

# Dynamic Replica (--max_frames 200 / 500)
python scripts/eval.py --dataset dynamic_replica --data <DynamicReplica>/test --max_frames 500 \
    --backbone point4d --ckpt point4d_final.pt --masks masks/dr_test --out results/dr500_recall4d

# TAPVid-3D ADT (300 frames)
python scripts/eval.py --dataset tapvid3d --data <TAPVid3D>/adt --max_frames 300 \
    --backbone point4d --ckpt point4d_final.pt --masks masks/adt --out results/adt_recall4d
```

Add `--no_recall` (and drop `--masks`) to evaluate the backbone alone. For 4RC, use `--backbone 4rc` and drop `--ckpt`. Each run prints EPE, EPE_dyn, APD, SR and the time per video, and saves them to `<out>/summary.txt`.

With several GPUs, start one process per GPU with `--shard i --nshards n`, then merge:

```bash
python scripts/eval.py --merge results/po1000_recall4d --ref results/po1000_point4d
```
## Applying Recall4D to another backbone (4RC)

Recall4D is training-free and not tied to one backbone. Short-horizon 4D trackers such as 4RC process only one window of frames, so we first extend them to long videos with the selection-based hand-off of [Point4D](https://github.com/point-4d/Point4D) (Table 6 of its paper): consecutive windows overlap, and each point is re-queried in the next window at the overlap frame where its projected depth agrees best with the predicted depth. All short-horizon baselines in our paper are extended with this same strategy, implemented in `recall4d/dense.py`. Recall4D then runs on top of the extended tracker.

```bash
# 4RC extended to long videos with the selection-based hand-off
python scripts/demo.py --input video.mp4 --backbone 4rc --no_recall --out outputs/tracks_4rc.npz

# 4RC + Recall4D
python scripts/demo.py --input video.mp4 --backbone 4rc --mask masks/video
```

To add a backbone of your own, write an adapter, which is one small class. A backbone that answers 3D queries follows `recall4d/backbones/point4d.py`; one that predicts pointmaps, cameras and the motion of a reference frame's pixels follows `recall4d/backbones/fourrc.py`. See [docs/ADD_BACKBONE.md](docs/ADD_BACKBONE.md).

## Citation

```bibtex
@article{lyu2026recall4d,
  title={Recall4D: Forgetting, Not Misalignment, Limits Long-Horizon Feed-Forward 4D Reconstruction},
  author={Lyu, Tianle},
  journal={arXiv preprint arXiv:2611.33655},
  year={2026}
}
```
## Acknowledgements
Recall4D builds upon [Point4D](https://github.com/point-4d/Point4D): our main results run its released model, unchanged. It is training-free, which is only possible because others shared their models. We thank the authors of Point4D and of the other backbones we evaluate it on:
[SpatialTrackerV2](https://github.com/henry123-boy/SpaTrackerV2) | [TraceAnything](https://github.com/ByteDance-Seed/TraceAnything) | [Any4D](https://github.com/Any-4D/Any4D) | [V-DPM](https://github.com/eldar/vdpm) | [4RC](https://github.com/Luo-Yihang/4RC) | [Track4World](https://github.com/TencentARC/Track4World) | [TrackEverything](https://github.com/ayushjain1144/trackeverything)

We also thank the authors of the models we apply it to beyond 4D tracking:
[CoTracker3](https://github.com/facebookresearch/co-tracker) | [VGGT-Long](https://github.com/DengKaiCQ/VGGT-Long) | [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything)

## Contact
If you have any questions, please feel free to reach out to me at `tianlel@andrew.cmu.edu`.
