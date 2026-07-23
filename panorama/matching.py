from __future__ import annotations

import time

import cv2
import numpy as np

from .config import PanoramaConfig
from .models import FeatureSet, PairMatch


def _mutual_ratio_matches(
    desc_a: np.ndarray,
    desc_b: np.ndarray,
    cfg: PanoramaConfig,
) -> list[cv2.DMatch]:
    matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    ab = matcher.knnMatch(desc_a, desc_b, k=2)
    ba = matcher.knnMatch(desc_b, desc_a, k=2)

    good_ab: dict[tuple[int, int], cv2.DMatch] = {}
    for pair in ab:
        if len(pair) == 2 and pair[0].distance < cfg.lowe_ratio * pair[1].distance:
            m = pair[0]
            good_ab[(m.queryIdx, m.trainIdx)] = m
    if not cfg.mutual_check:
        return sorted(good_ab.values(), key=lambda m: m.distance)

    good_ba: set[tuple[int, int]] = set()
    for pair in ba:
        if len(pair) == 2 and pair[0].distance < cfg.lowe_ratio * pair[1].distance:
            m = pair[0]
            good_ba.add((m.trainIdx, m.queryIdx))
    return sorted(
        [m for key, m in good_ab.items() if key in good_ba],
        key=lambda m: m.distance,
    )


def _polygon_area(points: np.ndarray) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def _validate_homography(
    H: np.ndarray,
    shape_i: tuple[int, int],
    shape_j: tuple[int, int],
    cfg: PanoramaConfig,
) -> bool:
    if H.shape != (3, 3) or not np.isfinite(H).all() or abs(H[2, 2]) < 1e-10:
        return False
    H = H / H[2, 2]
    if abs(np.linalg.det(H)) < 1e-10 or np.linalg.cond(H) > 1e10:
        return False

    hi, wi = shape_i[:2]
    hj, wj = shape_j[:2]
    corners = np.float32([[0, 0], [wi, 0], [wi, hi], [0, hi]]).reshape(-1, 1, 2)
    try:
        projected = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    except cv2.error:
        return False
    if not np.isfinite(projected).all():
        return False
    area_ratio = _polygon_area(projected) / max(float(wi * hi), 1.0)
    if not (cfg.min_pair_area_ratio <= area_ratio <= cfg.max_pair_area_ratio):
        return False
    max_dim = float(max(wi, hi, wj, hj))
    if float(np.max(np.abs(projected))) > cfg.max_pair_coordinate_factor * max_dim:
        return False
    return bool(cv2.isContourConvex(projected.astype(np.float32)))


def symmetric_transfer_error(
    H: np.ndarray,
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    mask: np.ndarray,
) -> float:
    keep = mask.astype(bool).ravel()
    if not np.any(keep):
        return float("inf")
    a = pts_a[keep].reshape(-1, 1, 2)
    b = pts_b[keep].reshape(-1, 1, 2)
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return float("inf")
    ab = cv2.perspectiveTransform(a, H).reshape(-1, 2)
    ba = cv2.perspectiveTransform(b, H_inv).reshape(-1, 2)
    e1 = np.linalg.norm(ab - pts_b[keep], axis=1)
    e2 = np.linalg.norm(ba - pts_a[keep], axis=1)
    return float(np.mean(0.5 * (e1 + e2)))


def estimate_pair(
    i: int,
    j: int,
    feat_i: FeatureSet,
    feat_j: FeatureSet,
    shape_i: tuple[int, int],
    shape_j: tuple[int, int],
    cfg: PanoramaConfig,
) -> PairMatch | None:
    t0 = time.perf_counter()
    if feat_i.descriptors is None or feat_j.descriptors is None:
        return None
    matches = _mutual_ratio_matches(feat_i.descriptors, feat_j.descriptors, cfg)
    if len(matches) < cfg.min_pair_matches:
        return None

    pts_i = np.float32([feat_i.keypoints[m.queryIdx].pt for m in matches])
    pts_j = np.float32([feat_j.keypoints[m.trainIdx].pt for m in matches])
    method = cv2.USAC_MAGSAC if hasattr(cv2, "USAC_MAGSAC") else cv2.RANSAC
    H, mask = cv2.findHomography(
        pts_i,
        pts_j,
        method,
        ransacReprojThreshold=float(cfg.ransac_threshold),
        maxIters=int(cfg.ransac_max_iters),
        confidence=float(cfg.ransac_confidence),
    )
    if H is None or mask is None:
        return None
    if not _validate_homography(H, shape_i, shape_j, cfg):
        return None

    mask_bool = mask.ravel().astype(bool)
    inliers = int(mask_bool.sum())
    ratio = inliers / max(len(matches), 1)
    error = symmetric_transfer_error(H, pts_i, pts_j, mask_bool)
    if (
        inliers < cfg.min_pair_inliers
        or ratio < cfg.min_pair_inlier_ratio
        or error > cfg.max_pair_error
    ):
        return None
    confidence = float((inliers * ratio) / (1.0 + error))
    return PairMatch(
        i=i,
        j=j,
        points_i=pts_i,
        points_j=pts_j,
        matches=matches,
        homography_i_to_j=(H / H[2, 2]).astype(np.float64),
        inlier_mask=mask_bool,
        inliers=inliers,
        inlier_ratio=float(ratio),
        symmetric_error=float(error),
        confidence=confidence,
        elapsed_seconds=float(time.perf_counter() - t0),
    )


def draw_pair_matches(
    image_i: np.ndarray,
    image_j: np.ndarray,
    feat_i: FeatureSet,
    feat_j: FeatureSet,
    pair: PairMatch,
    max_matches: int,
) -> tuple[np.ndarray, np.ndarray]:
    all_matches = pair.matches[:max_matches]
    all_vis = cv2.drawMatches(
        image_i,
        feat_i.keypoints,
        image_j,
        feat_j.keypoints,
        all_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    inlier_matches = [
        m for m, keep in zip(pair.matches, pair.inlier_mask) if keep
    ][:max_matches]
    inlier_vis = cv2.drawMatches(
        image_i,
        feat_i.keypoints,
        image_j,
        feat_j.keypoints,
        inlier_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    return all_vis, inlier_vis
