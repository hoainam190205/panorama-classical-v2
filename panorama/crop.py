from __future__ import annotations

import cv2
import numpy as np


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return 0, 0, mask.shape[1], mask.shape[0]
    return int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)


def _largest_rectangle(binary: np.ndarray) -> tuple[int, int, int, int]:
    h, w = binary.shape
    heights = np.zeros(w, dtype=np.int32)
    best_area = 0
    best = (0, 0, w, h)
    for y in range(h):
        heights = np.where(binary[y] > 0, heights + 1, 0)
        stack: list[int] = []
        for x in range(w + 1):
            current = heights[x] if x < w else 0
            while stack and current < heights[stack[-1]]:
                top = stack.pop()
                height = int(heights[top])
                left = stack[-1] + 1 if stack else 0
                width = x - left
                area = height * width
                if area > best_area:
                    best_area = area
                    best = (left, y - height + 1, x, y + 1)
            stack.append(x)
    return best


def crop_panorama(
    image: np.ndarray,
    mask: np.ndarray,
    mode: str,
    margin: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float], tuple[int, int, int, int]]:
    before_valid = int(np.count_nonzero(mask))
    before_area = int(mask.size)

    if mode == "bbox":
        box = _bbox(mask)
    elif mode == "soft":
        kernel = np.ones((7, 7), dtype=np.uint8)
        eroded = cv2.erode((mask > 0).astype(np.uint8), kernel, iterations=1)
        box = _bbox(eroded if np.any(eroded) else mask)
    elif mode == "strict":
        scale = max(1, int(np.ceil(max(mask.shape) / 1200)))
        small = mask[::scale, ::scale]
        x1, y1, x2, y2 = _largest_rectangle((small > 0).astype(np.uint8))
        box = (x1 * scale, y1 * scale, min(mask.shape[1], x2 * scale), min(mask.shape[0], y2 * scale))
    else:
        raise ValueError(f"Crop mode không hợp lệ: {mode}")

    x1, y1, x2, y2 = box
    x1 = max(0, x1 + margin)
    y1 = max(0, y1 + margin)
    x2 = min(mask.shape[1], x2 - margin)
    y2 = min(mask.shape[0], y2 - margin)
    if x2 <= x1 or y2 <= y1:
        x1, y1, x2, y2 = _bbox(mask)

    cropped_image = image[y1:y2, x1:x2].copy()
    cropped_mask = mask[y1:y2, x1:x2].copy()
    after_valid = int(np.count_nonzero(cropped_mask))
    after_area = int(cropped_mask.size)
    metrics = {
        "black_border_ratio_before_crop": 1.0 - before_valid / max(before_area, 1),
        "black_border_ratio_after_crop": 1.0 - after_valid / max(after_area, 1),
        "content_retention": after_valid / max(before_valid, 1),
    }
    return cropped_image, cropped_mask, metrics, (x1, y1, x2, y2)
