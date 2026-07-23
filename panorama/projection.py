from __future__ import annotations

import cv2
import numpy as np


def resize_keep_aspect(image: np.ndarray, max_width: int) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    if w <= max_width:
        return image.copy(), 1.0
    scale = max_width / float(w)
    out = cv2.resize(
        image,
        (int(round(w * scale)), int(round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return out, scale


def project_image(image: np.ndarray, projection: str, focal_scale: float) -> tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    if projection == "plane":
        return image.copy(), np.full((h, w), 255, dtype=np.uint8)

    f = max(w, h) * float(focal_scale)
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    xs, ys = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32),
    )
    theta = (xs - cx) / f
    map_x = f * np.tan(theta) + cx

    if projection == "cylindrical":
        map_y = (ys - cy) / np.cos(theta) + cy
    elif projection == "spherical":
        phi = (ys - cy) / f
        map_y = f * np.tan(phi) / np.cos(theta) + cy
    else:
        raise ValueError(f"Projection không hỗ trợ: {projection}")

    projected = cv2.remap(
        image,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    ones = np.full((h, w), 255, dtype=np.uint8)
    mask = cv2.remap(
        ones,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return projected, np.where(mask > 0, 255, 0).astype(np.uint8)
