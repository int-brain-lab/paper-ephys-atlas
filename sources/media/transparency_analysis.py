"""Lossless RGBA8 order-discrepancy metrics (no acceptance tolerance changes)."""

from __future__ import annotations

import numpy as np

THRESHOLDS = (0, 1, 2, 4)


def components(mask):
    """8-connected components, largest first; coordinates are top-left x/y."""
    pending = set(zip(*np.nonzero(mask)))
    result = []
    while pending:
        seed = pending.pop()
        stack, pixels = [seed], []
        while stack:
            y, x = stack.pop()
            pixels.append((x, y))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    neighbour = (y + dy, x + dx)
                    if neighbour in pending:
                        pending.remove(neighbour)
                        stack.append(neighbour)
        xy = np.asarray(pixels)
        result.append(
            {
                "pixels": len(xy),
                "bbox_xyxy_exclusive": [*xy.min(0).tolist(), *(xy.max(0) + 1).tolist()],
            }
        )
    return sorted(
        result, key=lambda item: (-item["pixels"], item["bbox_xyxy_exclusive"])
    )


def region_stats(delta):
    rgb = delta[..., :3].max(-1)
    changed = rgb[rgb > 0]
    histogram = np.bincount(rgb.ravel(), minlength=256)
    return {
        "pixels": int(rgb.size),
        "rgb_max": int(rgb.max()) if rgb.size else 0,
        "alpha_max": int(delta[..., 3].max()) if rgb.size else 0,
        "alpha_changed": int(np.count_nonzero(delta[..., 3])),
        "rgb_counts_gt": {str(t): int(np.count_nonzero(rgb > t)) for t in THRESHOLDS},
        "rgb_fractions_gt": {
            str(t): float(np.count_nonzero(rgb > t) / rgb.size) if rgb.size else 0
            for t in THRESHOLDS
        },
        "rgb_max_histogram": {str(i): int(n) for i, n in enumerate(histogram) if n},
        "absolute_channel_histograms_rgba": [
            {
                str(i): int(n)
                for i, n in enumerate(np.bincount(delta[..., c].ravel(), minlength=256))
                if n
            }
            for c in range(4)
        ],
        "absolute_channel_sum_rgba": delta.sum(axis=(0, 1)).tolist(),
        "absolute_channel_max_rgba": delta.max(axis=(0, 1)).tolist()
        if rgb.size
        else [0] * 4,
        "mean_abs_channel_rgba": delta.mean(axis=(0, 1)).tolist()
        if rgb.size
        else [0] * 4,
        "mean_max_rgb_whole": float(rgb.mean()) if rgb.size else 0,
        "mean_max_rgb_changed": float(changed.mean()) if changed.size else 0,
        "percentiles_max_rgb_whole": dict(
            zip(
                ("50", "95", "99", "99.9", "100"),
                np.percentile(rgb, [50, 95, 99, 99.9, 100]).tolist(),
            )
        )
        if rgb.size
        else {},
        "percentiles_max_rgb_changed": dict(
            zip(
                ("50", "95", "99", "99.9", "100"),
                np.percentile(changed, [50, 95, 99, 99.9, 100]).tolist(),
            )
        )
        if changed.size
        else {},
    }


def compare(first, second, roi=None):
    """Compare exact uint8 RGBA. ROI is integer [x0,y0,x1,y1], exclusive end."""
    if (
        first.dtype != np.uint8
        or first.shape != second.shape
        or second.dtype != np.uint8
        or first.ndim != 3
        or first.shape[-1] != 4
    ):
        raise ValueError("requires matching uint8 H×W×4 RGBA")
    height, width = first.shape[:2]
    roi = [0, 0, width, height] if roi is None else list(roi)
    x0, y0, x1, y1 = roi
    if any(not isinstance(v, (int, np.integer)) for v in roi) or not (
        0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
    ):
        raise ValueError("invalid ROI")
    delta = np.abs(first.astype(np.int16) - second.astype(np.int16))
    rgb = delta[..., :3].max(-1)
    yy, xx = np.nonzero(rgb > 1)
    bbox = (
        [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]
        if len(xx)
        else None
    )
    # Stable severity then row-major rank, not arbitrary argpartition ties.
    positions = np.flatnonzero(rgb)
    positions = positions[np.argsort(-rgb.ravel()[positions], kind="stable")][:12]
    table = []
    for pos in positions:
        y, x = divmod(int(pos), width)
        table.append(
            {
                "x": x,
                "y": y,
                "a_rgba": first[y, x].tolist(),
                "b_rgba": second[y, x].tolist(),
                "abs_rgba": delta[y, x].tolist(),
            }
        )
    outside_mask = np.ones((height, width), bool)
    outside_mask[y0:y1, x0:x1] = False
    outside = delta[outside_mask].reshape(-1, 1, 4)
    return {
        "full": region_stats(delta),
        "scene_roi": region_stats(delta[y0:y1, x0:x1]),
        "outside_roi": region_stats(outside),
        "roi_xyxy_exclusive": roi,
        "bbox_gt1_xyxy_exclusive": bbox,
        "centroid_gt1_xy": [float(xx.mean()), float(yy.mean())] if len(xx) else None,
        "components_gt1": components(rgb > 1),
        "top_pixels": table,
        "strict_rgba8_delta_le1": bool(delta.max() <= 1),
    }


def unique_comparisons(records):
    """Group duplicate exact native image pairs without dropping requested states."""
    groups = {}
    for record in records:
        groups.setdefault(tuple(record["rgba_hashes"]), []).append(record["id"])
    return list(groups.values())
