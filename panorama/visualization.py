from __future__ import annotations

import cv2
import numpy as np

from .models import PairMatch, PreparedImage


def draw_overlap_graph(
    prepared: list[PreparedImage],
    component: list[int],
    pairs: list[PairMatch],
    reference: int,
) -> np.ndarray:
    n = len(component)
    width = 900
    height = 650
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    center = np.asarray([width / 2, height / 2])
    radius = min(width, height) * 0.34
    positions: dict[int, tuple[int, int]] = {}
    for pos, idx in enumerate(component):
        angle = 2.0 * np.pi * pos / max(n, 1) - np.pi / 2
        xy = center + radius * np.asarray([np.cos(angle), np.sin(angle)])
        positions[idx] = (int(xy[0]), int(xy[1]))

    max_conf = max((pair.confidence for pair in pairs), default=1.0)
    for pair in pairs:
        if pair.i not in positions or pair.j not in positions:
            continue
        thickness = max(1, int(round(1 + 5 * pair.confidence / max_conf)))
        cv2.line(canvas, positions[pair.i], positions[pair.j], (120, 120, 120), thickness)

    for idx in component:
        color = (40, 140, 40) if idx == reference else (180, 100, 40)
        cv2.circle(canvas, positions[idx], 34, color, -1)
        cv2.circle(canvas, positions[idx], 34, (30, 30, 30), 2)
        label = prepared[idx].name[:16]
        cv2.putText(canvas, label, (positions[idx][0] - 45, positions[idx][1] + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
    return canvas
