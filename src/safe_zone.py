import cv2
import numpy as np


def compute_turbulence_map(frame):
    """Local texture variance — high = rough/turbulent water, low = calm surface."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F)


def is_region_excluded(candidate_point, exclusion_boxes, margin=15):
    """Reject a candidate point if it falls inside or near any other detected object's bbox."""
    cx, cy = candidate_point
    for (ex1, ey1, ex2, ey2) in exclusion_boxes:
        if (ex1 - margin) <= cx <= (ex2 + margin) and (ey1 - margin) <= cy <= (ey2 + margin):
            return True
    return False


def find_safe_zone_heuristic(frame, person_bbox, exclusion_boxes=None,
                               search_radius=150, step=15,
                               variance_threshold=80, min_distance_from_person=40):
    """Scans a grid around the person for low-turbulence, non-excluded regions.
    Returns None if nothing qualifies (honest fallback rather than guessing)."""
    if exclusion_boxes is None:
        exclusion_boxes = []

    x1, y1, x2, y2 = person_bbox
    px, py = (x1 + x2) // 2, (y1 + y2) // 2
    h, w = frame.shape[:2]

    laplacian = compute_turbulence_map(frame)

    candidates = []
    for dx in range(-search_radius, search_radius + 1, step):
        for dy in range(-search_radius, search_radius + 1, step):
            cx, cy = px + dx, py + dy
            dist = (dx ** 2 + dy ** 2) ** 0.5
            if dist < min_distance_from_person or not (0 <= cx < w and 0 <= cy < h):
                continue
            if is_region_excluded((cx, cy), exclusion_boxes):
                continue

            patch = laplacian[max(0, cy - 10):cy + 10, max(0, cx - 10):cx + 10]
            if patch.size == 0:
                continue
            variance = patch.var()

            if variance < variance_threshold:
                candidates.append(((cx, cy), variance, dist))

    if not candidates:
        return None

    candidates.sort(key=lambda c: (c[1], c[2]))
    return candidates[0][0]