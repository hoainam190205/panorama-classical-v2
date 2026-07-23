from __future__ import annotations

import cv2
import numpy as np

from .config import PanoramaConfig
from .models import FeatureSet


def _harris_response(gray_f: np.ndarray, sigma: float, k: float) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray_f, (0, 0), sigmaX=sigma, sigmaY=sigma)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    a = cv2.GaussianBlur(gx * gx, (0, 0), sigmaX=sigma, sigmaY=sigma)
    b = cv2.GaussianBlur(gx * gy, (0, 0), sigmaX=sigma, sigmaY=sigma)
    c = cv2.GaussianBlur(gy * gy, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return a * c - b * b - k * (a + c) ** 2


def _normalized_laplacian(gray_f: np.ndarray, sigma: float) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray_f, (0, 0), sigmaX=sigma, sigmaY=sigma)
    lap = cv2.Laplacian(blurred, cv2.CV_32F, ksize=3)
    return np.abs((sigma ** 2) * lap)


def _anms(
    points: np.ndarray,
    responses: np.ndarray,
    scales: np.ndarray,
    cfg: PanoramaConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(points) == 0:
        return points, responses, scales, np.zeros(0, dtype=np.float32)

    order = np.argsort(-responses)
    points = points[order][: cfg.candidate_safety_cap]
    responses = responses[order][: cfg.candidate_safety_cap]
    scales = scales[order][: cfg.candidate_safety_cap]

    radii2 = np.full(len(points), np.inf, dtype=np.float64)
    for idx in range(1, len(points)):
        stronger = responses[:idx] > cfg.anms_robustness * responses[idx]
        if not np.any(stronger):
            continue
        delta = points[:idx][stronger] - points[idx]
        radii2[idx] = float(np.min(np.sum(delta * delta, axis=1)))

    keep = np.where(radii2 >= cfg.anms_radius ** 2)[0]
    if len(keep) < cfg.min_keypoints:
        keep = np.unique(
            np.r_[keep, np.arange(min(cfg.min_keypoints, len(points)))]
        )

    # The cap is a memory guard, not the selection criterion.
    if len(keep) > cfg.keypoint_safety_cap:
        ranked = keep[np.argsort(-radii2[keep])[: cfg.keypoint_safety_cap]]
        keep = np.sort(ranked)

    return (
        points[keep],
        responses[keep],
        scales[keep],
        np.sqrt(radii2[keep]).astype(np.float32),
    )


def detect_harris_laplace(
    gray: np.ndarray,
    valid_mask: np.ndarray,
    cfg: PanoramaConfig,
) -> FeatureSet:
    gray_f = gray.astype(np.float32) / 255.0
    sigmas = np.asarray(
        [cfg.sigma0 * (cfg.scale_step ** i) for i in range(cfg.scale_levels)],
        dtype=np.float32,
    )
    responses = [_harris_response(gray_f, float(s), cfg.harris_k) for s in sigmas]
    laps = [_normalized_laplacian(gray_f, float(s)) for s in sigmas]
    kernel = np.ones((cfg.nms_window, cfg.nms_window), dtype=np.uint8)
    valid = valid_mask > 0

    candidate_points: list[tuple[float, float]] = []
    candidate_responses: list[float] = []
    candidate_scales: list[float] = []

    for level, (response, lap) in enumerate(zip(responses, laps)):
        positive = response[(response > 0) & valid]
        if positive.size == 0:
            continue
        threshold = float(np.percentile(positive, cfg.harris_percentile))
        local_max = response >= cv2.dilate(response, kernel)
        scale_max = np.ones_like(valid, dtype=bool)
        if level > 0:
            scale_max &= lap >= laps[level - 1]
        if level + 1 < len(laps):
            scale_max &= lap >= laps[level + 1]
        mask = valid & local_max & scale_max & (response >= threshold)
        ys, xs = np.where(mask)
        for y, x in zip(ys.tolist(), xs.tolist()):
            candidate_points.append((float(x), float(y)))
            candidate_responses.append(float(response[y, x]))
            candidate_scales.append(float(sigmas[level]))

    if not candidate_points:
        return FeatureSet([], None, np.empty((0, 2), np.float32), np.empty(0), np.empty(0))

    pts = np.asarray(candidate_points, dtype=np.float32)
    resp = np.asarray(candidate_responses, dtype=np.float32)
    scl = np.asarray(candidate_scales, dtype=np.float32)
    pts, resp, scl, _ = _anms(pts, resp, scl, cfg)

    keypoints = [
        cv2.KeyPoint(float(x), float(y), max(3.0, float(6.0 * sigma)), -1.0, float(r))
        for (x, y), r, sigma in zip(pts, resp, scl)
    ]
    sift = cv2.SIFT_create()
    keypoints, descriptors = sift.compute(gray, keypoints)
    if descriptors is None or not keypoints:
        return FeatureSet([], None, np.empty((0, 2), np.float32), np.empty(0), np.empty(0))

    points = np.asarray([kp.pt for kp in keypoints], dtype=np.float32)
    out_resp = np.asarray([kp.response for kp in keypoints], dtype=np.float32)
    out_scales = np.asarray([kp.size / 6.0 for kp in keypoints], dtype=np.float32)
    return FeatureSet(keypoints, descriptors.astype(np.float32), points, out_resp, out_scales)


def keypoint_coverage(points: np.ndarray, shape: tuple[int, int], grid: tuple[int, int] = (8, 6)) -> float:
    if len(points) == 0:
        return 0.0
    h, w = shape[:2]
    gx, gy = grid
    xs = np.clip((points[:, 0] / max(w, 1) * gx).astype(int), 0, gx - 1)
    ys = np.clip((points[:, 1] / max(h, 1) * gy).astype(int), 0, gy - 1)
    occupied = len(set(zip(xs.tolist(), ys.tolist())))
    return occupied / float(gx * gy)


def draw_keypoints(image: np.ndarray, features: FeatureSet) -> np.ndarray:
    return cv2.drawKeypoints(
        image,
        features.keypoints,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
