from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from panorama import PanoramaConfig, stitch_images


def make_images() -> list[np.ndarray]:
    canvas = np.full((420, 1000, 3), 230, dtype=np.uint8)
    rng = np.random.default_rng(7)
    for _ in range(120):
        x = int(rng.integers(20, 980))
        y = int(rng.integers(20, 400))
        radius = int(rng.integers(3, 13))
        color = tuple(int(v) for v in rng.integers(20, 220, size=3))
        cv2.circle(canvas, (x, y), radius, color, -1)
    for x in range(60, 960, 120):
        cv2.putText(canvas, f"P{x}", (x, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
    return [canvas[:, 0:520].copy(), canvas[:, 240:760].copy(), canvas[:, 480:1000].copy()]


def main() -> None:
    images = make_images()
    cfg = PanoramaConfig(
        projection="plane",
        max_width=700,
        harris_percentile=96.0,
        anms_radius=12,
        min_pair_matches=10,
        min_pair_inliers=8,
        min_pair_inlier_ratio=0.2,
        seam_finder="graphcut_color_grad",
        max_canvas_megapixels=20,
    )
    result = stitch_images(images, ["left.png", "middle.png", "right.png"], cfg)
    out = Path("outputs/smoke_test.jpg")
    out.parent.mkdir(exist_ok=True)
    assert cv2.imwrite(str(out), result.panorama)
    assert result.panorama.size > 0
    assert result.metrics["stitched_images"] >= 2
    print("PASS", result.panorama.shape, result.metrics)


if __name__ == "__main__":
    main()
