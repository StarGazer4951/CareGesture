"""Prepare subject-separated v2 train/test datasets with train-only flip augmentation.

Reads `dataset/caregesture_v2_raw.csv` and writes:
- `dataset/train_v2.csv`       (unaugmented, ~80%, grouped by user_id)
- `dataset/train_v2_aug.csv`   (original + horizontally mirrored training rows)
- `dataset/test_v2.csv`        (unaugmented, ~20%, zero user_id overlap with train)
- `reports/dataset_v2_summary.txt`

Leaves all original v1 datasets untouched as backups.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from feature_utils import (
    ALL_MODEL_FEATURE_COLUMNS,
    GEOM_FEATURE_COLUMNS,
    GESTURE_TO_MEANING,
    NORM_LANDMARK_COLUMNS,
    TARGET_CLASSES,
    compute_geometric_features,
    flatten_grouped,
    flip_normalized_landmarks_x,
    unflatten_grouped,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
INPUT_CSV = DATASET_DIR / "caregesture_v2_raw.csv"
TRAIN_OUT = DATASET_DIR / "train_v2.csv"
TRAIN_AUG_OUT = DATASET_DIR / "train_v2_aug.csv"
TEST_OUT = DATASET_DIR / "test_v2.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
SUMMARY_PATH = REPORTS_DIR / "dataset_v2_summary.txt"

META_COLUMNS = [
    "label",
    "meaning",
    "filename",
    "user_id",
    "handedness",
    "augmented",
]


def _swap_handedness(value: str) -> str:
    if value == "Left":
        return "Right"
    if value == "Right":
        return "Left"
    return value


def augment_with_horizontal_flip(train_df: pd.DataFrame) -> pd.DataFrame:
    """Create horizontally mirrored copies of training rows and recompute geometry."""
    flipped_rows = []
    for _, row in train_df.iterrows():
        norm_vals = row[NORM_LANDMARK_COLUMNS].to_numpy(dtype=np.float64)
        norm_coords = unflatten_grouped(norm_vals)
        flipped_coords = flip_normalized_landmarks_x(norm_coords)
        flipped_geom = compute_geometric_features(flipped_coords)

        new_row = dict(zip(NORM_LANDMARK_COLUMNS, flatten_grouped(flipped_coords)))
        new_row.update(zip(GEOM_FEATURE_COLUMNS, flipped_geom))
        new_row["label"] = row["label"]
        new_row["meaning"] = row["meaning"]
        new_row["filename"] = row["filename"]
        new_row["user_id"] = row["user_id"]
        new_row["handedness"] = _swap_handedness(str(row["handedness"]))
        new_row["augmented"] = 1
        flipped_rows.append(new_row)

    flipped_df = pd.DataFrame(flipped_rows, columns=train_df.columns)
    combined = pd.concat([train_df, flipped_df], ignore_index=True)
    return combined


def main() -> None:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Missing extracted v2 CSV: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)

    # Validate extracted features before splitting
    missing_cols = [c for c in ALL_MODEL_FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected feature columns: {missing_cols[:5]}")

    feature_matrix = df[ALL_MODEL_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(feature_matrix).all():
        raise ValueError("Extracted dataset contains NaN or infinite values.")

    # Verify wrist is centered at origin (0, 0, 0)
    wrist_max_err = float(np.max(np.abs(df[["nx0", "ny0", "nz0"]].to_numpy())))
    if wrist_max_err > 1e-6:
        raise ValueError(f"Wrist landmarks are not centered! max |err|={wrist_max_err}")

    # Verify every label maps cleanly to an approved meaning
    unknown_labels = set(df["label"].unique()) - set(GESTURE_TO_MEANING.keys())
    if unknown_labels:
        raise ValueError(f"Unexpected labels in dataset: {unknown_labels}")

    # Select clean columns
    keep_cols = ALL_MODEL_FEATURE_COLUMNS + [
        "label", "meaning", "filename", "user_id", "handedness"
    ]
    clean_df = df[keep_cols].copy()
    clean_df["augmented"] = 0

    # Subject-separated stratified ~80/20 split (fold 0 of 5-fold StratifiedGroupKFold)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(
        sgkf.split(
            clean_df[ALL_MODEL_FEATURE_COLUMNS],
            clean_df["label"],
            groups=clean_df["user_id"],
        )
    )

    train_df = clean_df.iloc[train_idx].reset_index(drop=True)
    test_df = clean_df.iloc[test_idx].reset_index(drop=True)

    # Train-only horizontal-flip augmentation
    train_aug_df = augment_with_horizontal_flip(train_df)

    # Strict leakage checks
    train_users = set(train_df["user_id"])
    test_users = set(test_df["user_id"])
    aug_users = set(train_aug_df["user_id"])
    train_files = set(zip(train_df["label"], train_df["filename"]))
    test_files = set(zip(test_df["label"], test_df["filename"]))

    assert train_users.isdisjoint(test_users), "Leakage: user_id overlap in train/test!"
    assert aug_users.isdisjoint(test_users), "Leakage: user_id overlap in train_aug/test!"
    assert train_files.isdisjoint(test_files), "Leakage: file overlap in train/test!"

    # Save datasets
    train_df.to_csv(TRAIN_OUT, index=False)
    train_aug_df.to_csv(TRAIN_AUG_OUT, index=False)
    test_df.to_csv(TEST_OUT, index=False)

    # Check normalization bounds
    norm_vals = clean_df[NORM_LANDMARK_COLUMNS].to_numpy(dtype=np.float64)
    nx = clean_df[[f"nx{i}" for i in range(21)]].to_numpy(dtype=np.float64)
    ny = clean_df[[f"ny{i}" for i in range(21)]].to_numpy(dtype=np.float64)
    max_radii = np.max(np.sqrt(nx ** 2 + ny ** 2), axis=1)

    lines = [
        "=== CAREGESTURE V2 DATASET PREPARATION SUMMARY ===",
        f"Source CSV: {INPUT_CSV}",
        f"Total clean rows: {len(clean_df)}",
        f"Train rows (original): {len(train_df)} ({len(train_df) / len(clean_df) * 100:.1f}%)",
        f"Train rows (with train-only flip aug): {len(train_aug_df)}",
        f"Test rows (original, never augmented): {len(test_df)} ({len(test_df) / len(clean_df) * 100:.1f}%)",
        f"Model feature count: {len(ALL_MODEL_FEATURE_COLUMNS)} "
        f"({len(NORM_LANDMARK_COLUMNS)} normalized coords + {len(GEOM_FEATURE_COLUMNS)} geometric)",
        "",
        "--- NORMALIZATION & LEAKAGE CHECKS ---",
        f"Max |wrist error| (nx0, ny0, nz0): {wrist_max_err:.2e}",
        f"Normalized 2D max radius per hand: min={max_radii.min():.6f}, max={max_radii.max():.6f}",
        f"All normalized coord range: [{norm_vals.min():.4f}, {norm_vals.max():.4f}]",
        f"User ID overlap (train vs test): {len(train_users & test_users)}",
        f"User ID overlap (train_aug vs test): {len(aug_users & test_users)}",
        f"File overlap (train vs test): {len(train_files & test_files)}",
        f"Unique user_ids: train={len(train_users)}, test={len(test_users)}",
        f"Augmented rows in test_v2.csv: {int(test_df['augmented'].sum())}",
        "",
        "--- FINE-GRAINED LABEL DISTRIBUTION ---",
        pd.DataFrame({
            "train": train_df["label"].value_counts(),
            "train_aug": train_aug_df["label"].value_counts(),
            "test": test_df["label"].value_counts(),
        }).reindex(TARGET_CLASSES, fill_value=0).to_string(),
        "",
        "--- MAPPED MEANING DISTRIBUTION ---",
        pd.DataFrame({
            "train": train_df["meaning"].value_counts(),
            "train_aug": train_aug_df["meaning"].value_counts(),
            "test": test_df["meaning"].value_counts(),
        }).to_string(),
    ]

    summary_text = "\n".join(lines)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(summary_text + "\n", encoding="utf-8")

    print(summary_text)
    print(f"\nSaved:\n  {TRAIN_OUT}\n  {TRAIN_AUG_OUT}\n  {TEST_OUT}\n  {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
