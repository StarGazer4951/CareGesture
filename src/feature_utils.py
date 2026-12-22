"""Shared gesture mapping, landmark normalization, and geometric feature utilities.

Both dataset extraction/preparation and live inference should import from this
module so feature definitions and normalization can never drift apart.
"""

from __future__ import annotations

import numpy as np

# Fine-grained HaGRID class -> CareGesture patient request meaning
GESTURE_TO_MEANING: dict[str, str] = {
    "palm": "help",
    "stop": "help",
    "call": "call_caregiver",
    "like": "comfort",
    "dislike": "discomfort",
    "fist": "food",
    "three": "water",
    "three2": "water",
    "no_gesture": "neutral",
}

TARGET_CLASSES: list[str] = list(GESTURE_TO_MEANING.keys())
MEANING_CLASSES: list[str] = [
    "help",
    "call_caregiver",
    "comfort",
    "discomfort",
    "food",
    "water",
    "neutral",
]

# Grouped coordinate column ordering (x0-x20, y0-y20, z0-z20)
RAW_LANDMARK_COLUMNS: list[str] = [
    f"{axis}{i}" for axis in ("x", "y", "z") for i in range(21)
]
NORM_LANDMARK_COLUMNS: list[str] = [
    f"n{axis}{i}" for axis in ("x", "y", "z") for i in range(21)
]

# Triplets (a, b, c) defining joint angle at vertex b
JOINT_ANGLE_TRIPLETS: list[tuple[str, int, int, int]] = [
    ("ang_thumb_cmc", 0, 1, 2),
    ("ang_thumb_mcp", 1, 2, 3),
    ("ang_thumb_ip", 2, 3, 4),
    ("ang_index_mcp", 0, 5, 6),
    ("ang_index_pip", 5, 6, 7),
    ("ang_index_dip", 6, 7, 8),
    ("ang_middle_mcp", 0, 9, 10),
    ("ang_middle_pip", 9, 10, 11),
    ("ang_middle_dip", 10, 11, 12),
    ("ang_ring_mcp", 0, 13, 14),
    ("ang_ring_pip", 13, 14, 15),
    ("ang_ring_dip", 14, 15, 16),
    ("ang_pinky_mcp", 0, 17, 18),
    ("ang_pinky_pip", 17, 18, 19),
    ("ang_pinky_dip", 18, 19, 20),
]

TIP_INDICES: list[int] = [4, 8, 12, 16, 20]
PIP_OR_MCP_INDICES: list[int] = [2, 6, 10, 14, 18]  # thumb uses MCP(2); others PIP

PINCH_PAIRS: list[tuple[str, int, int]] = [
    ("d_4_8", 4, 8),
    ("d_4_12", 4, 12),
    ("d_4_16", 4, 16),
    ("d_4_20", 4, 20),
]

SPREAD_PAIRS: list[tuple[str, int, int]] = [
    ("d_8_12", 8, 12),
    ("d_12_16", 12, 16),
    ("d_16_20", 16, 20),
    ("d_4_5", 4, 5),
]

GEOM_FEATURE_COLUMNS: list[str] = (
    [name for name, _, _, _ in JOINT_ANGLE_TRIPLETS]
    + [f"d_wrist_tip{i}" for i in TIP_INDICES]
    + [name for name, _, _ in PINCH_PAIRS]
    + [name for name, _, _ in SPREAD_PAIRS]
    + ["normal_x", "normal_y", "normal_z"]
    + ["thumb_dy_wrist", "thumb_dy_mcp"]
    + [f"ext_tip{i}" for i in TIP_INDICES]
)

ALL_MODEL_FEATURE_COLUMNS: list[str] = NORM_LANDMARK_COLUMNS + GEOM_FEATURE_COLUMNS


def _joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Return angle (radians, 0..pi) at vertex b formed by vectors ba and bc."""
    ba = a - b
    bc = c - b
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if denom < 1e-8:
        return 0.0
    cos_val = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
    return float(np.arccos(cos_val))


def landmarks_to_raw_array(landmarks) -> np.ndarray:
    """Convert 21 MediaPipe landmarks into shape (21, 3) array [x, y, z]."""
    return np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float64)


def flatten_grouped(coords: np.ndarray) -> list[float]:
    """Flatten (21, 3) coords into [x0..x20, y0..y20, z0..z20]."""
    return (
        coords[:, 0].tolist()
        + coords[:, 1].tolist()
        + coords[:, 2].tolist()
    )


def unflatten_grouped(values: np.ndarray | list[float]) -> np.ndarray:
    """Convert grouped 63-length vector back into shape (21, 3) array."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (63,):
        raise ValueError(f"Expected 63 landmark values, got shape {arr.shape}")
    return np.column_stack((arr[0:21], arr[21:42], arr[42:63]))


def normalize_landmarks(
    coords: np.ndarray,
    image_width: float,
    image_height: float,
) -> np.ndarray:
    """Wrist-relative, aspect-ratio-corrected, scale-invariant normalization.

    1. Convert normalized image coords (x, y, z) to isotropic pixel-proportional
       space using width for x/z and height for y (per MediaPipe conventions).
    2. Subtract wrist landmark p0 so p0 sits at (0, 0, 0).
    3. Divide (dx, dy, dz) by the maximum 2D radial distance from the wrist so
       monocular z noise does not distort hand scale.
    4. Preserve image orientation (do NOT rotation-normalize) so like/dislike
       and palm/back orientation remain distinguishable.
    """
    pts = np.asarray(coords, dtype=np.float64).copy()
    if pts.shape != (21, 3):
        raise ValueError(f"Expected (21, 3) landmarks, got {pts.shape}")

    pts[:, 0] *= float(image_width)
    pts[:, 1] *= float(image_height)
    pts[:, 2] *= float(image_width)

    pts -= pts[0]  # Translate wrist to origin

    radial_2d = np.linalg.norm(pts[:, :2], axis=1)
    scale = float(np.max(radial_2d))
    if scale < 1e-6:
        raise ValueError("Degenerate hand landmarks: scale is near zero.")

    pts /= scale
    return pts


def compute_geometric_features(norm_coords: np.ndarray) -> list[float]:
    """Compute 38 domain-specific geometric features from normalized (21, 3) coords."""
    pts = np.asarray(norm_coords, dtype=np.float64)
    if pts.shape != (21, 3):
        raise ValueError(f"Expected (21, 3) normalized landmarks, got {pts.shape}")

    feats: list[float] = []

    # 1. Joint flexion angles (15)
    for _, i, j, k in JOINT_ANGLE_TRIPLETS:
        feats.append(_joint_angle(pts[i], pts[j], pts[k]))

    # 2. Fingertip-to-wrist distances (5)
    for tip in TIP_INDICES:
        feats.append(float(np.linalg.norm(pts[tip] - pts[0])))

    # 3. Thumb-tip pinch distances (4)
    for _, a, b in PINCH_PAIRS:
        feats.append(float(np.linalg.norm(pts[a] - pts[b])))

    # 4. Adjacent finger spread distances (4)
    for _, a, b in SPREAD_PAIRS:
        feats.append(float(np.linalg.norm(pts[a] - pts[b])))

    # 5. Palm normal vector (3): cross(index_mcp - wrist, pinky_mcp - wrist)
    v1 = pts[5] - pts[0]
    v2 = pts[17] - pts[0]
    normal = np.cross(v1, v2)
    n_norm = float(np.linalg.norm(normal))
    if n_norm > 1e-8:
        normal = normal / n_norm
    else:
        normal = np.zeros(3, dtype=np.float64)
    feats.extend(normal.tolist())

    # 6. Thumb vertical direction relative to wrist and MCP (2)
    feats.append(float(pts[4, 1] - pts[0, 1]))
    feats.append(float(pts[4, 1] - pts[2, 1]))

    # 7. Finger extension ratios: d(tip, wrist) / d(pip_or_mcp, wrist) (5)
    for tip, mid in zip(TIP_INDICES, PIP_OR_MCP_INDICES):
        d_tip = float(np.linalg.norm(pts[tip] - pts[0]))
        d_mid = float(np.linalg.norm(pts[mid] - pts[0]))
        feats.append(d_tip / (d_mid + 1e-6))

    return feats


def flip_normalized_landmarks_x(norm_coords: np.ndarray) -> np.ndarray:
    """Horizontally mirror wrist-centered (21, 3) coordinates across x=0."""
    flipped = np.asarray(norm_coords, dtype=np.float64).copy()
    flipped[:, 0] = -flipped[:, 0]
    return flipped


def extract_feature_dict(
    landmarks,
    image_width: float,
    image_height: float,
    include_geometry: bool = True,
) -> dict[str, float]:
    """Return a dict mapping model feature names to values for live inference."""
    raw = landmarks_to_raw_array(landmarks)
    norm = normalize_landmarks(raw, image_width, image_height)
    values = flatten_grouped(norm)
    cols = list(NORM_LANDMARK_COLUMNS)
    if include_geometry:
        values.extend(compute_geometric_features(norm))
        cols.extend(GEOM_FEATURE_COLUMNS)
    return dict(zip(cols, values))


def map_probabilities_to_meanings(
    classes: list[str] | np.ndarray,
    probabilities: np.ndarray,
) -> tuple[dict[str, float], str, float]:
    """Aggregate fine-grained HaGRID class probabilities into CareGesture meanings."""
    meaning_probs: dict[str, float] = {m: 0.0 for m in MEANING_CLASSES}
    for cls_name, prob in zip(classes, probabilities):
        meaning = GESTURE_TO_MEANING[str(cls_name)]
        meaning_probs[meaning] += float(prob)
    best_meaning = max(meaning_probs, key=meaning_probs.get)
    return meaning_probs, best_meaning, meaning_probs[best_meaning]
