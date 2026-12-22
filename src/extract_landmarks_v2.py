"""Extract v2 hand landmarks from the approved HaGRID subset using bbox cropping.

Outputs a NEW file `dataset/caregesture_v2_raw.csv` and an audit report
`reports/extraction_v2_summary.txt`, leaving all original v1 datasets untouched.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import mediapipe as mp
import pandas as pd

from feature_utils import (
    GEOM_FEATURE_COLUMNS,
    GESTURE_TO_MEANING,
    NORM_LANDMARK_COLUMNS,
    RAW_LANDMARK_COLUMNS,
    TARGET_CLASSES,
    compute_geometric_features,
    flatten_grouped,
    landmarks_to_raw_array,
    normalize_landmarks,
)

# Resolve paths from project root regardless of current working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
ANNOTATIONS_PATH = DATASET_DIR / "annotations.json"
MODEL_PATH = PROJECT_ROOT / "hand_landmarker.task"
OUTPUT_CSV = DATASET_DIR / "caregesture_v2_raw.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
SUMMARY_PATH = REPORTS_DIR / "extraction_v2_summary.txt"

# Crop padding ratios (tried in order; avoids grabbing resting second hands)
PADDING_SCHEDULE = (0.35, 0.60)
MAX_CENTER_DISTANCE_RATIO = 0.65  # relative to max(bbox_w, bbox_h)


def get_target_bbox(entry: dict, target_label: str) -> list[float] | None:
    """Return the largest normalized [x, y, w, h] bbox matching target_label."""
    bboxes = entry.get("bboxes", [])
    labels = entry.get("labels", [])
    candidates = [
        bbox for bbox, lbl in zip(bboxes, labels) if lbl == target_label
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda b: b[2] * b[3])


def crop_with_padding(
    image,
    bbox: list[float],
    padding_ratio: float,
) -> tuple[object, tuple[int, int, int, int]]:
    """Crop image around normalized [x, y, w, h] bbox with relative padding."""
    h, w = image.shape[:2]
    bx, by, bw, bh = bbox

    x1 = bx * w
    y1 = by * h
    x2 = (bx + bw) * w
    y2 = (by + bh) * h

    pad_x = bw * w * padding_ratio
    pad_y = bh * h * padding_ratio

    cx1 = max(0, int(math.floor(x1 - pad_x)))
    cy1 = max(0, int(math.floor(y1 - pad_y)))
    cx2 = min(w, int(math.ceil(x2 + pad_x)))
    cy2 = min(h, int(math.ceil(y2 + pad_y)))

    return image[cy1:cy2, cx1:cx2], (cx1, cy1, cx2, cy2)


def select_hand_for_bbox(
    result,
    crop_box: tuple[int, int, int, int],
    target_bbox: list[float],
    img_w: int,
    img_h: int,
) -> tuple[int, float] | None:
    """Pick the detected hand whose centroid is closest to the target bbox center.

    Returns (hand_index, normalized_center_distance) or None if too far away.
    """
    if not result.hand_landmarks:
        return None

    cx1, cy1, cx2, cy2 = crop_box
    crop_w = max(1, cx2 - cx1)
    crop_h = max(1, cy2 - cy1)

    bx, by, bw, bh = target_bbox
    target_cx = (bx + bw / 2.0) * img_w
    target_cy = (by + bh / 2.0) * img_h
    bbox_scale = max(bw * img_w, bh * img_h, 1.0)

    best_idx = None
    best_dist = float("inf")

    for idx, hand in enumerate(result.hand_landmarks):
        hx = sum(p.x for p in hand) / len(hand) * crop_w + cx1
        hy = sum(p.y for p in hand) / len(hand) * crop_h + cy1
        dist_ratio = math.hypot(hx - target_cx, hy - target_cy) / bbox_scale
        if dist_ratio < best_dist:
            best_dist = dist_ratio
            best_idx = idx

    if best_idx is None or best_dist > MAX_CENTER_DISTANCE_RATIO:
        return None
    return best_idx, best_dist


def map_crop_landmarks_to_full_image(
    crop_coords,
    crop_box: tuple[int, int, int, int],
    img_w: int,
    img_h: int,
):
    """Map landmark coords from crop-normalized space back to full-image space."""
    cx1, cy1, cx2, cy2 = crop_box
    crop_w = float(cx2 - cx1)
    crop_h = float(cy2 - cy1)

    full = crop_coords.copy()
    full[:, 0] = (crop_coords[:, 0] * crop_w + cx1) / float(img_w)
    full[:, 1] = (crop_coords[:, 1] * crop_h + cy1) / float(img_h)
    full[:, 2] = (crop_coords[:, 2] * crop_w) / float(img_w)
    return full


def main() -> None:
    if not ANNOTATIONS_PATH.exists():
        raise FileNotFoundError(f"Missing annotations file: {ANNOTATIONS_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing MediaPipe model: {MODEL_PATH}")

    with ANNOTATIONS_PATH.open("r", encoding="utf-8") as f:
        annotations = json.load(f)

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    rows = []
    failures: list[tuple[str, str, str]] = []

    with HandLandmarker.create_from_options(options) as landmarker:
        for folder in TARGET_CLASSES:
            meaning = GESTURE_TO_MEANING[folder]
            folder_path = DATASET_DIR / folder
            cls_ann = annotations.get(folder, {})

            images = sorted(
                p for p in folder_path.iterdir()
                if p.suffix.lower() in (".jpg", ".jpeg", ".png")
            )

            print(f"Processing {folder} ({meaning}): {len(images)} images...")
            cls_ok = 0

            for image_path in images:
                entry = cls_ann.get(image_path.stem)
                if entry is None:
                    failures.append((folder, image_path.name, "missing_annotation"))
                    continue

                target_bbox = get_target_bbox(entry, folder)
                if target_bbox is None:
                    failures.append((folder, image_path.name, "missing_target_bbox"))
                    continue

                user_id = entry.get("user_id")
                if not user_id:
                    failures.append((folder, image_path.name, "missing_user_id"))
                    continue

                image = cv2.imread(str(image_path))
                if image is None:
                    failures.append((folder, image_path.name, "unreadable_image"))
                    continue

                img_h, img_w = image.shape[:2]
                multi_hand = len(entry.get("labels", [])) > 1

                selected = None
                crop_strategy = None
                used_crop_box = None
                center_dist = None
                best_result = None

                for pad_ratio in PADDING_SCHEDULE:
                    crop, crop_box = crop_with_padding(image, target_bbox, pad_ratio)
                    if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
                        continue

                    rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb_crop,
                    )
                    result = landmarker.detect(mp_image)
                    picked = select_hand_for_bbox(
                        result, crop_box, target_bbox, img_w, img_h
                    )
                    if picked is not None:
                        selected = picked[0]
                        center_dist = picked[1]
                        crop_strategy = f"crop_{int(pad_ratio * 100)}"
                        used_crop_box = crop_box
                        best_result = result
                        break

                if selected is None or best_result is None or used_crop_box is None:
                    failures.append((folder, image_path.name, "no_hand_in_target_bbox"))
                    continue

                hand = best_result.hand_landmarks[selected]
                crop_coords = landmarks_to_raw_array(hand)
                full_coords = map_crop_landmarks_to_full_image(
                    crop_coords, used_crop_box, img_w, img_h
                )

                try:
                    norm_coords = normalize_landmarks(full_coords, img_w, img_h)
                except ValueError:
                    failures.append((folder, image_path.name, "degenerate_landmarks"))
                    continue

                geom_feats = compute_geometric_features(norm_coords)

                handedness = "Unknown"
                handedness_score = float("nan")
                if best_result.handedness and selected < len(best_result.handedness):
                    cat = best_result.handedness[selected][0]
                    handedness = cat.category_name
                    handedness_score = float(cat.score)

                row = (
                    flatten_grouped(full_coords)
                    + flatten_grouped(norm_coords)
                    + geom_feats
                    + [
                        folder,
                        meaning,
                        image_path.name,
                        user_id,
                        handedness,
                        round(handedness_score, 6),
                        crop_strategy,
                        round(center_dist, 6),
                        img_w,
                        img_h,
                        int(multi_hand),
                    ]
                )
                rows.append(row)
                cls_ok += 1

            print(f"  -> {cls_ok}/{len(images)} extracted")

    columns = (
        RAW_LANDMARK_COLUMNS
        + NORM_LANDMARK_COLUMNS
        + GEOM_FEATURE_COLUMNS
        + [
            "label",
            "meaning",
            "filename",
            "user_id",
            "handedness",
            "handedness_score",
            "crop_strategy",
            "bbox_center_dist",
            "img_width",
            "img_height",
            "multi_hand_image",
        ]
    )

    df = pd.DataFrame(rows, columns=columns)
    if df.empty:
        raise ValueError("No landmarks were extracted. Check dataset and annotations.")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    # Build summary report
    total_images = len(df) + len(failures)
    fail_df = pd.DataFrame(failures, columns=["label", "filename", "reason"])

    lines = [
        "=== CAREGESTURE V2 EXTRACTION SUMMARY ===",
        f"Output CSV: {OUTPUT_CSV}",
        f"Total images scanned: {total_images}",
        f"Successful extractions: {len(df)} ({len(df) / total_images * 100:.1f}%)",
        f"Failed / skipped: {len(failures)} ({len(failures) / total_images * 100:.1f}%)",
        f"Unique user_ids: {df['user_id'].nunique()}",
        f"Multi-hand source images extracted: {int(df['multi_hand_image'].sum())}",
        f"NaN values in feature columns: {int(df[NORM_LANDMARK_COLUMNS + GEOM_FEATURE_COLUMNS].isna().sum().sum())}",
        "",
        "--- PER-CLASS (FINE-GRAINED) COUNTS ---",
        df["label"].value_counts().reindex(TARGET_CLASSES, fill_value=0).to_string(),
        "",
        "--- PER-MEANING COUNTS ---",
        df["meaning"].value_counts().to_string(),
        "",
        "--- CROP STRATEGY BREAKDOWN ---",
        df["crop_strategy"].value_counts().to_string(),
        "",
        "--- HANDEDNESS BREAKDOWN ---",
        df["handedness"].value_counts().to_string(),
        "",
        "--- FAILURE REASONS ---",
        fail_df["reason"].value_counts().to_string() if not fail_df.empty else "None",
    ]
    if not fail_df.empty:
        lines.extend([
            "",
            "--- FAILURES BY CLASS & REASON ---",
            pd.crosstab(fail_df["label"], fail_df["reason"]).to_string(),
        ])

    summary_text = "\n".join(lines)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(summary_text + "\n", encoding="utf-8")

    print("\n" + summary_text)
    print(f"\nSaved summary report to: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
