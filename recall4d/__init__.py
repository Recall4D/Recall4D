"""Recall4D: remembering instead of re-predicting, for long-horizon feed-forward 4D tracking.

    recall4d.tracker   the main implementation, on Point4D           Recall4DConfig, track
    recall4d.dense     the same method for dense backbones (4RC)     DenseConfig, track_dense
"""
from .dense import DenseBackbone, DenseConfig  # noqa: F401
from .dense import track as track_dense  # noqa: F401
from .tracker import QueryBackbone, Recall4DConfig, Recall4DTracker, track  # noqa: F401

__version__ = "0.2.0"
