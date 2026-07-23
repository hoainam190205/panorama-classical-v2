from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass(slots=True)
class PreparedImage:
    index: int
    name: str
    original: np.ndarray
    image: np.ndarray
    gray: np.ndarray
    valid_mask: np.ndarray
    resize_scale: float


@dataclass(slots=True)
class FeatureSet:
    keypoints: list[cv2.KeyPoint]
    descriptors: np.ndarray | None
    points: np.ndarray
    responses: np.ndarray
    scales: np.ndarray


@dataclass(slots=True)
class PairMatch:
    i: int
    j: int
    points_i: np.ndarray
    points_j: np.ndarray
    matches: list[cv2.DMatch]
    homography_i_to_j: np.ndarray
    inlier_mask: np.ndarray
    inliers: int
    inlier_ratio: float
    symmetric_error: float
    confidence: float
    elapsed_seconds: float

    @property
    def inlier_points_i(self) -> np.ndarray:
        return self.points_i[self.inlier_mask]

    @property
    def inlier_points_j(self) -> np.ndarray:
        return self.points_j[self.inlier_mask]


@dataclass(slots=True)
class PanoramaResult:
    panorama: np.ndarray
    raw_panorama: np.ndarray
    valid_mask: np.ndarray
    metrics: dict[str, Any]
    pair_table: list[dict[str, Any]]
    timings: dict[str, float]
    intermediates: dict[str, Any] = field(default_factory=dict)
    selected_indices: list[int] = field(default_factory=list)
    reference_index: int = 0
