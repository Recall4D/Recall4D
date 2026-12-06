"""Datasets of the evaluation.  Every loader returns the same per-sequence dict:
name, images (T, H, W, 3) uint8, H, W, xyz (T, N, 3) world, vis (T, N), valid (T, N), K (T, 3, 3),
w2c (T, 4, 4) OpenCV, gt_cam0 (T, N, 3) ground truth in the camera frame of frame 0, reproj_px."""
import os

import numpy as np

from . import dynamic_replica, pointodyssey, tapvid3d


class PointOdyssey:
    """--data: a raw split directory, e.g. .../PointOdyssey/test"""

    def __init__(self, root, anno=None):
        self.root = root

    def sequences(self):
        return pointodyssey.list_sequences(self.root)

    def load(self, seq, max_frames, log=print):
        return pointodyssey.load_sequence(os.path.join(self.root, seq), max_frames, log=log)

    def frame_sources(self, seq, max_frames):
        d = os.path.join(self.root, seq, "rgbs")
        return [os.path.join(d, f) for f in pointodyssey._list_frames(d)[:max_frames]]


class DynamicReplica:
    """--data: a split directory of the DynamicStereo release, e.g. .../Dynamic_Replica/data/test"""

    def __init__(self, root, anno=None):
        self.index = dynamic_replica.DynamicReplicaIndex(root, anno)

    def sequences(self):
        return self.index.sequences()

    def load(self, seq, max_frames, log=print):
        return dynamic_replica.load_sequence(self.index, seq, max_frames, log=log)

    def frame_sources(self, seq, max_frames):
        base = self.index.base_dir(seq)
        return [os.path.join(base, fr["image"]["path"]) for fr in self.index.seqs[seq][:max_frames]]


class TapVid3D:
    """--data: a directory of TAPVid-3D .npz clips, e.g. .../tapvid3d_dataset/adt"""

    def __init__(self, root, anno=None):
        self.root = root

    def sequences(self):
        return tapvid3d.list_sequences(self.root)

    def load(self, seq, max_frames, log=print):
        return tapvid3d.load_sequence(os.path.join(self.root, seq + ".npz"), max_frames, log=log)

    def frame_sources(self, seq, max_frames):
        z = np.load(os.path.join(self.root, seq + ".npz"), allow_pickle=True)
        return [bytes(b) for b in z["images_jpeg_bytes"][:max_frames]]      # the stored JPEG bytes


DATASETS = {"pointodyssey": PointOdyssey, "dynamic_replica": DynamicReplica, "tapvid3d": TapVid3D}


def get_dataset(name, root, anno=None):
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    return DATASETS[name](root, anno)
