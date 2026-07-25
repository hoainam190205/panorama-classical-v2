from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class PanoramaConfig:
    # Input and projection
    max_width: int = 1000
    projection: str = "cylindrical"  # plane | cylindrical | spherical
    focal_scale: float = 1.20

    # Harris-Laplace detector + ANMS
    harris_k: float = 0.05
    harris_percentile: float = 98.5
    sigma0: float = 1.2
    scale_levels: int = 5
    scale_step: float = 1.41421356237
    nms_window: int = 7
    anms_radius: float = 20.0
    anms_robustness: float = 0.90
    min_keypoints: int = 120
    candidate_safety_cap: int = 3000
    keypoint_safety_cap: int = 1800

    # Descriptor and pairwise matching
    lowe_ratio: float = 0.75
    mutual_check: bool = True
    ransac_threshold: float = 3.0
    ransac_confidence: float = 0.999
    ransac_max_iters: int = 10000
    min_pair_matches: int = 18
    min_pair_inliers: int = 14
    min_pair_inlier_ratio: float = 0.25
    max_pair_error: float = 4.5

    # Pair/global geometry safety
    min_pair_area_ratio: float = 0.15
    max_pair_area_ratio: float = 8.0
    max_pair_coordinate_factor: float = 10.0
    max_global_warp_factor: float = 10.0
    max_canvas_megapixels: float = 120.0
    max_canvas_aspect: float = 25.0

    # Composition
    exposure_compensation: str = "gain_blocks"  # none | gain | gain_blocks
    seam_finder: str = "graphcut_color_grad"  # none | distance | graphcut_color | graphcut_color_grad
    blender: str = "multiband"  # feather | multiband
    multiband_levels: int = 5
    feather_sharpness: float = 0.02
    crop_mode: str = "soft"  # bbox | soft | strict
    crop_margin: int = 0

    # Diagnostics
    max_matches_to_draw: int = 100
    random_seed: int = 7

    def validate(self) -> None:
        if self.max_width < 320:
            raise ValueError("max_width phải >= 320")
        if self.projection not in {"plane", "cylindrical", "spherical"}:
            raise ValueError("projection không hợp lệ")
        if not (90.0 <= self.harris_percentile < 100.0):
            raise ValueError("harris_percentile phải nằm trong [90, 100)")
        if self.scale_levels < 3:
            raise ValueError("scale_levels phải >= 3")
        if self.nms_window < 3 or self.nms_window % 2 == 0:
            raise ValueError("nms_window phải là số lẻ >= 3")
        if self.anms_radius < 1:
            raise ValueError("anms_radius phải >= 1")
        if not (0.4 <= self.lowe_ratio < 1.0):
            raise ValueError("lowe_ratio phải nằm trong [0.4, 1.0)")
        if self.ransac_threshold <= 0:
            raise ValueError("ransac_threshold phải > 0")
        if self.exposure_compensation not in {"none", "gain", "gain_blocks"}:
            raise ValueError("exposure_compensation phải là none, gain hoặc gain_blocks")
        if self.multiband_levels < 1:
            raise ValueError("multiband_levels phải >= 1")
