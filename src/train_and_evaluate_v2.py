"""Stage 2: Train, compare, tune, and evaluate v2 CareGesture classifiers.

Strict validation design:
- Uses ONLY the v2 dataset (`dataset/train_v2.csv`, `dataset/test_v2.csv`,
  `dataset/caregesture_v2_raw.csv`). Never trains on v1 datasets.
- Runs subject-separated 5-fold StratifiedGroupKFold (grouped by `user_id`) on
  unaugmented `train_v2.csv`.
- Applies horizontal-flip augmentation ONLY inside each training fold, so
  validation folds contain only real, unaugmented images and original+flipped
  copies can NEVER enter different folds.
- Compares 4 classifiers: RBF-SVM, Random Forest, Extra Trees, MLP Classifier.
- Compares 2 main feature sets: 63 normalized coords vs 101 (63 + 38 geometric),
  plus a raw-63 baseline ablation on the exact same v2 split to verify whether
  wrist-relative scale-invariant normalization improves recognition.
- Evaluates final candidates on untouched `dataset/test_v2.csv` (fine-grained
  HaGRID labels AND mapped CareGesture requests), computes neutral FPR, and runs
  an out-of-distribution (OOD) rejection test on unused HaGRID classes.

Saves (without overwriting any v1 files or v2 extraction files):
- models/caregesture_v2_best.pkl
- reports/model_v2_config.json
- reports/model_v2_comparison.csv
- reports/evaluation_v2_report.txt
- reports/confusion_matrix_v2_fine.png
- reports/confusion_matrix_v2_meaning.png
- reports/ood_rejection_v2.png
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import ParameterSampler, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from feature_utils import (
    ALL_MODEL_FEATURE_COLUMNS,
    GEOM_FEATURE_COLUMNS,
    GESTURE_TO_MEANING,
    MEANING_CLASSES,
    NORM_LANDMARK_COLUMNS,
    RAW_LANDMARK_COLUMNS,
    TARGET_CLASSES,
    compute_geometric_features,
    extract_feature_dict,
    flatten_grouped,
    flip_normalized_landmarks_x,
    map_probabilities_to_meanings,
    unflatten_grouped,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

RAW_V2_CSV = DATASET_DIR / "caregesture_v2_raw.csv"
TRAIN_V2_CSV = DATASET_DIR / "train_v2.csv"
TEST_V2_CSV = DATASET_DIR / "test_v2.csv"
ANNOTATIONS_PATH = DATASET_DIR / "annotations.json"
LANDMARKER_PATH = PROJECT_ROOT / "hand_landmarker.task"

BEST_MODEL_PATH = MODELS_DIR / "caregesture_v2_best.pkl"
CONFIG_PATH = REPORTS_DIR / "model_v2_config.json"
COMPARISON_CSV = REPORTS_DIR / "model_v2_comparison.csv"
REPORT_PATH = REPORTS_DIR / "evaluation_v2_report.txt"
FINE_CM_PATH = REPORTS_DIR / "confusion_matrix_v2_fine.png"
MEANING_CM_PATH = REPORTS_DIR / "confusion_matrix_v2_meaning.png"
OOD_PLOT_PATH = REPORTS_DIR / "ood_rejection_v2.png"

CONFIDENCE_THRESHOLD = 0.60
OOD_CLASSES = ["peace", "point", "one", "four", "rock", "mute", "ok"]
OOD_IMAGES_PER_CLASS = 15


def build_base_models() -> dict[str, Pipeline]:
    return {
        "RBF-SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(
                kernel="rbf",
                C=10.0,
                gamma="scale",
                class_weight="balanced",
                random_state=42,
            )),
        ]),
        "Random Forest": Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=42,
                n_jobs=1,
            )),
        ]),
        "Extra Trees": Pipeline([
            ("clf", ExtraTreesClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=42,
                n_jobs=1,
            )),
        ]),
        "MLP": Pipeline([
            ("scaler", StandardScaler()),
            # Note: MLPClassifier does not support class_weight; fine-grained
            # classes are nearly uniform (71-80 train rows each, ratio 1.13x).
            ("clf", MLPClassifier(
                hidden_layer_sizes=(128, 64),
                alpha=1e-3,
                max_iter=600,
                early_stopping=True,
                n_iter_no_change=20,
                random_state=42,
            )),
        ]),
    }


def get_param_grid(model_name: str) -> dict:
    if model_name == "RBF-SVM":
        return {
            "clf__C": [1.0, 3.0, 10.0, 30.0, 100.0],
            "clf__gamma": ["scale", 0.005, 0.01, 0.02, 0.05, 0.1],
            "clf__class_weight": [None, "balanced"],
        }
    if model_name == "Random Forest":
        return {
            "clf__n_estimators": [200, 400, 600],
            "clf__max_depth": [None, 15, 25, 35],
            "clf__min_samples_split": [2, 4, 6],
            "clf__min_samples_leaf": [1, 2],
            "clf__max_features": ["sqrt", "log2"],
            "clf__class_weight": [None, "balanced"],
        }
    if model_name == "Extra Trees":
        return {
            "clf__n_estimators": [200, 400, 600],
            "clf__max_depth": [None, 15, 25, 35],
            "clf__min_samples_split": [2, 4, 6],
            "clf__min_samples_leaf": [1, 2],
            "clf__max_features": ["sqrt", "log2", 0.3],
            "clf__class_weight": [None, "balanced"],
        }
    if model_name == "MLP":
        return {
            "clf__hidden_layer_sizes": [(128, 64), (128, 64, 32), (256, 128), (64, 64)],
            "clf__alpha": [1e-4, 5e-4, 1e-3, 5e-3, 1e-2],
            "clf__learning_rate_init": [5e-4, 1e-3, 3e-3],
        }
    raise ValueError(f"Unknown model name: {model_name}")


def flip_augment_features(
    df: pd.DataFrame,
    feature_cols: list[str],
    feature_set_name: str,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return original + horizontally flipped training rows (features & labels).

    Strictly operates on the provided training fold only.
    """
    y_orig = df["label"].to_numpy()

    if feature_set_name == "raw_63":
        flipped = df[RAW_LANDMARK_COLUMNS].copy()
        for i in range(21):
            flipped[f"x{i}"] = 1.0 - flipped[f"x{i}"]
            flipped[f"z{i}"] = flipped[f"z{i}"]
        X_aug = pd.concat([df[feature_cols], flipped[feature_cols]], ignore_index=True)
        y_aug = np.concatenate([y_orig, y_orig])
        return X_aug, y_aug

    norm_matrix = df[NORM_LANDMARK_COLUMNS].to_numpy(dtype=np.float64)
    flipped_rows = []
    for vals in norm_matrix:
        coords = unflatten_grouped(vals)
        fcoords = flip_normalized_landmarks_x(coords)
        row = flatten_grouped(fcoords)
        if feature_set_name == "norm_plus_geom_101":
            row.extend(compute_geometric_features(fcoords))
        flipped_rows.append(row)

    flipped_df = pd.DataFrame(flipped_rows, columns=feature_cols)
    X_aug = pd.concat([df[feature_cols], flipped_df], ignore_index=True)
    y_aug = np.concatenate([y_orig, y_orig])
    return X_aug, y_aug


def build_precomputed_folds(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    feature_set_name: str,
    folds: list[tuple[np.ndarray, np.ndarray]],
    use_flip_aug: bool = True,
) -> list[tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]]:
    """Precompute subject-separated folds with augmentation strictly in train."""
    prepared = []
    for tr_idx, va_idx in folds:
        fold_tr = train_df.iloc[tr_idx]
        fold_va = train_df.iloc[va_idx]
        assert set(fold_tr["user_id"]).isdisjoint(set(fold_va["user_id"])), "Fold leakage!"
        if use_flip_aug:
            X_tr, y_tr = flip_augment_features(fold_tr, feature_cols, feature_set_name)
        else:
            X_tr = fold_tr[feature_cols].reset_index(drop=True)
            y_tr = fold_tr["label"].to_numpy()
        X_va = fold_va[feature_cols]
        y_va = fold_va["label"].to_numpy()
        prepared.append((X_tr, y_tr, X_va, y_va))
    return prepared


def cv_score_precomputed(
    estimator: Pipeline,
    prepared_folds: list[tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]],
) -> dict[str, float]:
    """Evaluate estimator across precomputed subject-separated folds."""
    accs, bal_accs, f1s = [], [], []
    for X_tr, y_tr, X_va, y_va in prepared_folds:
        m = clone(estimator)
        m.fit(X_tr, y_tr)
        pred = m.predict(X_va)

        accs.append(accuracy_score(y_va, pred))
        bal_accs.append(balanced_accuracy_score(y_va, pred))
        f1s.append(f1_score(y_va, pred, average="macro"))

    return {
        "cv_acc_mean": float(np.mean(accs)),
        "cv_acc_std": float(np.std(accs)),
        "cv_bal_acc_mean": float(np.mean(bal_accs)),
        "cv_f1_mean": float(np.mean(f1s)),
        "cv_f1_std": float(np.std(f1s)),
    }


def fit_with_probabilities(estimator: Pipeline, X_tr: pd.DataFrame, y_tr: np.ndarray) -> Pipeline:
    """Fit estimator; wrap SVC with CalibratedClassifierCV for probabilities."""
    model = clone(estimator)
    if isinstance(model.named_steps.get("clf"), SVC):
        model.fit(X_tr, y_tr)
        cal = CalibratedClassifierCV(clone(estimator), method="sigmoid", cv=5, ensemble=False)
        cal.fit(X_tr, y_tr)
        return cal
    model.fit(X_tr, y_tr)
    return model


def evaluate_on_test(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_fine_true: np.ndarray,
    y_meaning_true: np.ndarray,
) -> dict:
    classes = list(model.classes_)
    proba = model.predict_proba(X_test)
    pred_fine = np.array([classes[int(np.argmax(p))] for p in proba])

    pred_meaning = []
    meaning_confs = []
    for p in proba:
        _, best_m, best_c = map_probabilities_to_meanings(classes, p)
        pred_meaning.append(best_m)
        meaning_confs.append(best_c)
    pred_meaning = np.array(pred_meaning)
    meaning_confs = np.array(meaning_confs)

    neutral_mask = y_meaning_true == "neutral"
    neutral_fpr_raw = float(np.mean(pred_meaning[neutral_mask] != "neutral"))
    neutral_fpr_60 = float(
        np.mean((pred_meaning[neutral_mask] != "neutral") & (meaning_confs[neutral_mask] >= CONFIDENCE_THRESHOLD))
    )

    return {
        "pred_fine": pred_fine,
        "pred_meaning": pred_meaning,
        "meaning_confs": meaning_confs,
        "fine_acc": float(accuracy_score(y_fine_true, pred_fine)),
        "fine_bal_acc": float(balanced_accuracy_score(y_fine_true, pred_fine)),
        "fine_macro_f1": float(f1_score(y_fine_true, pred_fine, average="macro")),
        "meaning_acc": float(accuracy_score(y_meaning_true, pred_meaning)),
        "meaning_bal_acc": float(balanced_accuracy_score(y_meaning_true, pred_meaning)),
        "meaning_macro_f1": float(f1_score(y_meaning_true, pred_meaning, average="macro")),
        "neutral_fpr_raw": neutral_fpr_raw,
        "neutral_fpr_at_60": neutral_fpr_60,
    }


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    title: str,
    out_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_ood_rejection_test(
    model: Pipeline,
    feature_cols: list[str],
    include_geometry: bool,
) -> tuple[str, dict]:
    """Evaluate rejection rate on unused HaGRID classes using bbox cropping."""
    with ANNOTATIONS_PATH.open("r", encoding="utf-8") as f:
        annotations = json.load(f)

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER_PATH)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    classes = list(model.classes_)
    per_class_stats = {}

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        for ood_cls in OOD_CLASSES:
            folder = DATASET_DIR / ood_cls
            if not folder.exists():
                continue
            cls_ann = annotations.get(ood_cls, {})
            images = sorted(
                p for p in folder.iterdir()
                if p.suffix.lower() in (".jpg", ".jpeg", ".png")
            )[:OOD_IMAGES_PER_CLASS]

            extracted = 0
            rejected_neutral = 0
            rejected_lowconf = 0
            false_alerts = 0
            alert_targets = []

            for img_path in images:
                entry = cls_ann.get(img_path.stem)
                if not entry:
                    continue
                bboxes = [b for b, l in zip(entry.get("bboxes", []), entry.get("labels", [])) if l == ood_cls]
                if not bboxes:
                    continue
                bx, by, bw, bh = max(bboxes, key=lambda b: b[2] * b[3])

                image = cv2.imread(str(img_path))
                if image is None:
                    continue
                ih, iw = image.shape[:2]
                pad_x, pad_y = bw * iw * 0.35, bh * ih * 0.35
                cx1 = max(0, int(math.floor(bx * iw - pad_x)))
                cy1 = max(0, int(math.floor(by * ih - pad_y)))
                cx2 = min(iw, int(math.ceil((bx + bw) * iw + pad_x)))
                cy2 = min(ih, int(math.ceil((by + bh) * ih + pad_y)))
                crop = image[cy1:cy2, cx1:cx2]
                if crop.size == 0:
                    continue

                mp_img = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
                )
                res = landmarker.detect(mp_img)
                if not res.hand_landmarks:
                    continue

                # Pick hand closest to target bbox center
                tcx, tcy = (bx + bw / 2.0) * iw, (by + bh / 2.0) * ih
                ch, cw = crop.shape[:2]
                best_idx = min(
                    range(len(res.hand_landmarks)),
                    key=lambda idx: math.hypot(
                        sum(p.x for p in res.hand_landmarks[idx]) / 21 * cw + cx1 - tcx,
                        sum(p.y for p in res.hand_landmarks[idx]) / 21 * ch + cy1 - tcy,
                    ),
                )
                hand = res.hand_landmarks[best_idx]

                try:
                    feat_dict = extract_feature_dict(hand, cw, ch, include_geometry=include_geometry)
                except ValueError:
                    continue

                X_one = pd.DataFrame([[feat_dict[c] for c in feature_cols]], columns=feature_cols)
                proba = model.predict_proba(X_one)[0]
                _, pred_m, conf = map_probabilities_to_meanings(classes, proba)
                extracted += 1

                if pred_m == "neutral":
                    rejected_neutral += 1
                elif conf < CONFIDENCE_THRESHOLD:
                    rejected_lowconf += 1
                else:
                    false_alerts += 1
                    alert_targets.append(pred_m)

            if extracted > 0:
                rej_rate = (rejected_neutral + rejected_lowconf) / extracted
                per_class_stats[ood_cls] = {
                    "extracted": extracted,
                    "rejected_neutral": rejected_neutral,
                    "rejected_lowconf": rejected_lowconf,
                    "false_alerts": false_alerts,
                    "rejection_rate": round(rej_rate, 4),
                    "false_alert_rate": round(false_alerts / extracted, 4),
                    "top_false_targets": pd.Series(alert_targets).value_counts().head(2).to_dict() if alert_targets else {},
                }

    # Aggregate
    total_ext = sum(s["extracted"] for s in per_class_stats.values())
    total_neut = sum(s["rejected_neutral"] for s in per_class_stats.values())
    total_low = sum(s["rejected_lowconf"] for s in per_class_stats.values())
    total_fa = sum(s["false_alerts"] for s in per_class_stats.values())
    overall_rej = (total_neut + total_low) / total_ext if total_ext else 0.0

    # Save OOD plot
    if per_class_stats:
        names = list(per_class_stats.keys())
        neut_pcts = [per_class_stats[n]["rejected_neutral"] / per_class_stats[n]["extracted"] * 100 for n in names]
        low_pcts = [per_class_stats[n]["rejected_lowconf"] / per_class_stats[n]["extracted"] * 100 for n in names]
        fa_pcts = [per_class_stats[n]["false_alerts"] / per_class_stats[n]["extracted"] * 100 for n in names]

        fig, ax = plt.subplots(figsize=(9, 5))
        x = np.arange(len(names))
        ax.bar(x, neut_pcts, label="Rejected as neutral", color="#7f8c8d")
        ax.bar(x, low_pcts, bottom=neut_pcts, label=f"Rejected (<{int(CONFIDENCE_THRESHOLD*100)}% conf)", color="#f39c12")
        bottom2 = [a + b for a, b in zip(neut_pcts, low_pcts)]
        ax.bar(x, fa_pcts, bottom=bottom2, label="False alert (active request)", color="#e74c3c")
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylabel("Percentage of samples (%)")
        ax.set_ylim(0, 105)
        ax.set_title(f"OOD Rejection on Unused HaGRID Classes (Overall rejected: {overall_rej*100:.1f}%)")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(OOD_PLOT_PATH, dpi=150)
        plt.close(fig)

    lines = [
        f"Unused HaGRID classes tested: {len(per_class_stats)} ({total_ext} extracted hands)",
        f"Overall rejection rate (neutral OR <{int(CONFIDENCE_THRESHOLD*100)}% conf): {overall_rej:.4f} ({total_neut + total_low}/{total_ext})",
        f"  - Rejected as neutral:         {total_neut}/{total_ext} ({total_neut/total_ext*100:.1f}%)" if total_ext else "  - N/A",
        f"  - Rejected as low-conf (<60%): {total_low}/{total_ext} ({total_low/total_ext*100:.1f}%)" if total_ext else "  - N/A",
        f"  - False alerts (active req):   {total_fa}/{total_ext} ({total_fa/total_ext*100:.1f}%)" if total_ext else "  - N/A",
        "",
        "Per unused class:",
    ]
    for cls_name, s in per_class_stats.items():
        lines.append(
            f"  {cls_name:8s}: n={s['extracted']:2d} | rejected={s['rejection_rate']*100:5.1f}% "
            f"(neutral={s['rejected_neutral']}, lowconf={s['rejected_lowconf']}) | "
            f"false_alert={s['false_alerts']:2d} {s['top_false_targets']}"
        )

    summary_dict = {
        "total_extracted": total_ext,
        "overall_rejection_rate": round(overall_rej, 4),
        "rejected_neutral": total_neut,
        "rejected_lowconf": total_low,
        "false_alerts": total_fa,
        "per_class": per_class_stats,
    }
    return "\n".join(lines), summary_dict


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Load v2 datasets only (never train on v1)
    train_df = pd.read_csv(TRAIN_V2_CSV)
    test_df = pd.read_csv(TEST_V2_CSV)
    raw_v2 = pd.read_csv(RAW_V2_CSV)

    # Attach raw coords from caregesture_v2_raw.csv for the raw-vs-normalized ablation ONLY
    raw_key_cols = ["label", "filename"]
    raw_merge = raw_v2[raw_key_cols + RAW_LANDMARK_COLUMNS]
    train_with_raw = train_df.merge(raw_merge, on=raw_key_cols, how="inner")
    test_with_raw = test_df.merge(raw_merge, on=raw_key_cols, how="inner")
    assert len(train_with_raw) == len(train_df) and len(test_with_raw) == len(test_df)

    # Strict global subject-separation assertion
    assert set(train_df["user_id"]).isdisjoint(set(test_df["user_id"])), "Leakage between train_v2 and test_v2!"

    # Precompute subject-separated 5-fold splits on unaugmented train_v2.csv
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(
        sgkf.split(train_df[ALL_MODEL_FEATURE_COLUMNS], train_df["label"], groups=train_df["user_id"])
    )

    y_test_fine = test_df["label"].to_numpy()
    y_test_meaning = test_df["meaning"].to_numpy()

    # --- STEP 1: Raw-63 vs Normalized-63 vs Normalized+Geom-101 comparison ---
    feature_configs: list[tuple[str, list[str], pd.DataFrame, pd.DataFrame]] = [
        ("raw_63", RAW_LANDMARK_COLUMNS, train_with_raw, test_with_raw),
        ("norm_63", NORM_LANDMARK_COLUMNS, train_df, test_df),
        ("norm_plus_geom_101", ALL_MODEL_FEATURE_COLUMNS, train_df, test_df),
    ]

    comp_rows = []
    precomputed_aug_folds: dict[str, list] = {}
    print("=== STEP 1: SUBJECT-SEPARATED 5-FOLD CV (IN-FOLD TRAIN-ONLY FLIP AUG) ===")
    for feat_name, feat_cols, tr_src, te_src in feature_configs:
        print(f"\n-- Feature set: {feat_name} ({len(feat_cols)} features) --")
        prepared = build_precomputed_folds(tr_src, feat_cols, feat_name, folds, use_flip_aug=True)
        precomputed_aug_folds[feat_name] = prepared
        X_tr_full, y_tr_full = flip_augment_features(tr_src, feat_cols, feat_name)
        X_te_full = te_src[feat_cols]

        for model_name, base_model in build_base_models().items():
            cv_res = cv_score_precomputed(base_model, prepared)
            fitted = fit_with_probabilities(base_model, X_tr_full, y_tr_full)
            ev = evaluate_on_test(fitted, X_te_full, y_test_fine, y_test_meaning)

            comp_rows.append({
                "feature_set": feat_name,
                "n_features": len(feat_cols),
                "model": model_name,
                "stage": "baseline_infold_aug",
                "cv_fine_acc": round(cv_res["cv_acc_mean"], 4),
                "cv_fine_acc_std": round(cv_res["cv_acc_std"], 4),
                "cv_fine_bal_acc": round(cv_res["cv_bal_acc_mean"], 4),
                "cv_fine_macro_f1": round(cv_res["cv_f1_mean"], 4),
                "cv_fine_macro_f1_std": round(cv_res["cv_f1_std"], 4),
                "test_fine_acc": round(ev["fine_acc"], 4),
                "test_fine_bal_acc": round(ev["fine_bal_acc"], 4),
                "test_fine_macro_f1": round(ev["fine_macro_f1"], 4),
                "test_meaning_acc": round(ev["meaning_acc"], 4),
                "test_meaning_bal_acc": round(ev["meaning_bal_acc"], 4),
                "test_meaning_macro_f1": round(ev["meaning_macro_f1"], 4),
                "neutral_fpr_raw": round(ev["neutral_fpr_raw"], 4),
                "neutral_fpr_at_60": round(ev["neutral_fpr_at_60"], 4),
            })
            print(
                f"  {model_name:13s} | CV F1={cv_res['cv_f1_mean']:.4f} (+/-{cv_res['cv_f1_std']:.4f}) | "
                f"Test Fine Acc={ev['fine_acc']:.4f} | Test Meaning Acc={ev['meaning_acc']:.4f} | "
                f"NeutralFPR@60={ev['neutral_fpr_at_60']:.3f}"
            )

    comp_df = pd.DataFrame(comp_rows)

    # Choose between norm_63 and norm_plus_geom_101 strictly by mean CV macro-F1
    norm_only_scores = comp_df[comp_df["feature_set"].isin(["norm_63", "norm_plus_geom_101"])]
    best_feat_name = str(norm_only_scores.groupby("feature_set")["cv_fine_macro_f1"].mean().idxmax())
    best_feat_cols = NORM_LANDMARK_COLUMNS if best_feat_name == "norm_63" else ALL_MODEL_FEATURE_COLUMNS
    print(f"\nSelected feature set for tuning (by mean CV macro-F1): {best_feat_name} ({len(best_feat_cols)} features)")

    # --- STEP 2: Tune ALL 4 model families with strict in-fold augmentation ---
    print(f"\n=== STEP 2: HYPERPARAMETER TUNING ON {best_feat_name} (IN-FOLD AUGMENTED CV) ===")
    tuned_results = {}
    tuned_rows = []
    X_tr_final, y_tr_final = flip_augment_features(train_df, best_feat_cols, best_feat_name)
    X_te_final = test_df[best_feat_cols]
    best_prepared = precomputed_aug_folds[best_feat_name]

    for model_name, base_model in build_base_models().items():
        sampler = list(ParameterSampler(get_param_grid(model_name), n_iter=15, random_state=42))
        best_score = -1.0
        best_params = None
        best_cv = None

        for params in sampler:
            cand = clone(base_model).set_params(**params)
            cv_res = cv_score_precomputed(cand, best_prepared)
            if cv_res["cv_f1_mean"] > best_score:
                best_score = cv_res["cv_f1_mean"]
                best_params = params
                best_cv = cv_res

        assert best_params is not None and best_cv is not None
        final_model = fit_with_probabilities(
            clone(base_model).set_params(**best_params), X_tr_final, y_tr_final
        )
        ev = evaluate_on_test(final_model, X_te_final, y_test_fine, y_test_meaning)

        tuned_results[model_name] = {
            "estimator": final_model,
            "best_params": best_params,
            "cv": best_cv,
            "eval": ev,
        }
        tuned_rows.append({
            "feature_set": best_feat_name,
            "n_features": len(best_feat_cols),
            "model": model_name,
            "stage": "tuned_infold_aug",
            "cv_fine_acc": round(best_cv["cv_acc_mean"], 4),
            "cv_fine_acc_std": round(best_cv["cv_acc_std"], 4),
            "cv_fine_bal_acc": round(best_cv["cv_bal_acc_mean"], 4),
            "cv_fine_macro_f1": round(best_cv["cv_f1_mean"], 4),
            "cv_fine_macro_f1_std": round(best_cv["cv_f1_std"], 4),
            "test_fine_acc": round(ev["fine_acc"], 4),
            "test_fine_bal_acc": round(ev["fine_bal_acc"], 4),
            "test_fine_macro_f1": round(ev["fine_macro_f1"], 4),
            "test_meaning_acc": round(ev["meaning_acc"], 4),
            "test_meaning_bal_acc": round(ev["meaning_bal_acc"], 4),
            "test_meaning_macro_f1": round(ev["meaning_macro_f1"], 4),
            "neutral_fpr_raw": round(ev["neutral_fpr_raw"], 4),
            "neutral_fpr_at_60": round(ev["neutral_fpr_at_60"], 4),
        })
        print(
            f"  TUNED {model_name:13s} | CV F1={best_cv['cv_f1_mean']:.4f} (+/-{best_cv['cv_f1_std']:.4f}) | "
            f"Test Fine Acc={ev['fine_acc']:.4f} (F1={ev['fine_macro_f1']:.4f}) | "
            f"Test Meaning Acc={ev['meaning_acc']:.4f} (F1={ev['meaning_macro_f1']:.4f}) | "
            f"NeutralFPR@60={ev['neutral_fpr_at_60']:.3f}"
        )

    all_comp_df = pd.concat([comp_df, pd.DataFrame(tuned_rows)], ignore_index=True)
    all_comp_df.to_csv(COMPARISON_CSV, index=False)

    # Select winner strictly by subject-separated CV macro-F1 (no test-set peeking)
    winner_name = max(tuned_results.keys(), key=lambda k: tuned_results[k]["cv"]["cv_f1_mean"])
    winner = tuned_results[winner_name]
    winner_est = winner["estimator"]
    winner_ev = winner["eval"]

    # Ablation: same winning model WITHOUT flip augmentation
    unaug_prepared = build_precomputed_folds(
        train_df, best_feat_cols, best_feat_name, folds, use_flip_aug=False
    )
    winner_proto = clone(build_base_models()[winner_name]).set_params(**winner["best_params"])
    no_aug_cv = cv_score_precomputed(winner_proto, unaug_prepared)
    no_aug_model = fit_with_probabilities(
        winner_proto, train_df[best_feat_cols], train_df["label"].to_numpy()
    )
    no_aug_ev = evaluate_on_test(no_aug_model, X_te_final, y_test_fine, y_test_meaning)

    # Save confusion matrices
    save_confusion_matrix(
        y_test_fine,
        winner_ev["pred_fine"],
        labels=TARGET_CLASSES,
        title=f"CareGesture v2 Fine-Grained ({winner_name}, {best_feat_name})",
        out_path=FINE_CM_PATH,
    )
    save_confusion_matrix(
        y_test_meaning,
        winner_ev["pred_meaning"],
        labels=MEANING_CLASSES,
        title=f"CareGesture v2 Mapped Requests ({winner_name}, {best_feat_name})",
        out_path=MEANING_CM_PATH,
    )

    # OOD rejection evaluation on unused HaGRID classes
    print("\n=== STEP 3: OOD REJECTION TEST ON UNUSED HAGRID CLASSES ===")
    ood_text, ood_stats = run_ood_rejection_test(
        winner_est, best_feat_cols, include_geometry=(best_feat_name == "norm_plus_geom_101")
    )
    print(ood_text)

    # Save winning complete pipeline bundle
    serializable_params = {
        k: (list(v) if isinstance(v, tuple) else v)
        for k, v in winner["best_params"].items()
    }
    bundle = {
        "pipeline": winner_est,
        "model_name": winner_name,
        "feature_set": best_feat_name,
        "feature_columns": list(best_feat_cols),
        "include_geometry": best_feat_name == "norm_plus_geom_101",
        "classes": list(winner_est.classes_),
        "gesture_to_meaning": dict(GESTURE_TO_MEANING),
        "meaning_classes": list(MEANING_CLASSES),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "best_params": serializable_params,
        "cv_fine_macro_f1": winner["cv"]["cv_f1_mean"],
        "cv_fine_acc": winner["cv"]["cv_acc_mean"],
        "test_fine_acc": winner_ev["fine_acc"],
        "test_fine_macro_f1": winner_ev["fine_macro_f1"],
        "test_meaning_acc": winner_ev["meaning_acc"],
        "test_meaning_macro_f1": winner_ev["meaning_macro_f1"],
        "neutral_fpr_raw": winner_ev["neutral_fpr_raw"],
        "neutral_fpr_at_60": winner_ev["neutral_fpr_at_60"],
        "ood_stats": ood_stats,
    }
    joblib.dump(bundle, BEST_MODEL_PATH)

    # Save config JSON (everything except binary pipeline object)
    config_json = {k: v for k, v in bundle.items() if k != "pipeline"}
    CONFIG_PATH.write_text(json.dumps(config_json, indent=2) + "\n", encoding="utf-8")

    # V1 backup metrics (read-only) for reference
    v1_lines = []
    v1_test_path = DATASET_DIR / "test.csv"
    if v1_test_path.exists():
        v1_test = pd.read_csv(v1_test_path)
        X1, y1 = v1_test.drop("gesture", axis=1), v1_test["gesture"]
        for mname in ("caregesture_rf.pkl", "caregesture_best.pkl"):
            mp_path = MODELS_DIR / mname
            if mp_path.exists():
                m1 = joblib.load(mp_path)
                p1 = m1.predict(X1)
                v1_lines.append(
                    f"  {mname:22s}: acc={accuracy_score(y1, p1):.4f} | "
                    f"bal_acc={balanced_accuracy_score(y1, p1):.4f} | "
                    f"macro_f1={f1_score(y1, p1, average='macro'):.4f} (6 classes, raw coords, random split)"
                )

    # Feature-set mean CV summary
    feat_summary = (
        comp_df.groupby("feature_set")[["cv_fine_macro_f1", "test_fine_acc", "test_meaning_acc"]]
        .mean()
        .round(4)
        .to_string()
    )

    report_lines = [
        "=== CAREGESTURE V2 STAGE 2 EVALUATION REPORT ===",
        "Validation: 5-fold StratifiedGroupKFold (grouped by user_id), flip augmentation inside train folds only.",
        f"Selected Winner (by CV macro-F1): {winner_name}",
        f"Selected Feature Set: {best_feat_name} ({len(best_feat_cols)} features)",
        f"Best Params: {json.dumps(serializable_params)}",
        "",
        "--- MEAN PERFORMANCE BY FEATURE SET (4 BASELINE MODELS) ---",
        feat_summary,
        "",
        "--- WINNER CV RESULTS (UNTOUCHED UNAUGMENTED VAL FOLDS) ---",
        f"CV Fine-Grained Accuracy:     {winner['cv']['cv_acc_mean']:.4f} (+/- {winner['cv']['cv_acc_std']:.4f})",
        f"CV Fine-Grained Balanced Acc: {winner['cv']['cv_bal_acc_mean']:.4f}",
        f"CV Fine-Grained Macro-F1:     {winner['cv']['cv_f1_mean']:.4f} (+/- {winner['cv']['cv_f1_std']:.4f})",
        "",
        f"--- HELD-OUT SUBJECT-DISJOINT TEST SET (test_v2.csv, {len(test_df)} images, {test_df['user_id'].nunique()} unseen users) ---",
        f"Fine-Grained Accuracy:       {winner_ev['fine_acc']:.4f}",
        f"Fine-Grained Balanced Acc:   {winner_ev['fine_bal_acc']:.4f}",
        f"Fine-Grained Macro-F1:       {winner_ev['fine_macro_f1']:.4f}",
        f"Mapped Meaning Accuracy:     {winner_ev['meaning_acc']:.4f}",
        f"Mapped Meaning Balanced Acc: {winner_ev['meaning_bal_acc']:.4f}",
        f"Mapped Meaning Macro-F1:     {winner_ev['meaning_macro_f1']:.4f}",
        f"Neutral FPR (raw argmax):    {winner_ev['neutral_fpr_raw']:.4f}",
        f"Neutral FPR (at >=60% conf): {winner_ev['neutral_fpr_at_60']:.4f}",
        "",
        "--- TRAIN-ONLY FLIP AUGMENTATION ABLATION (WINNER PARAMS) ---",
        f"No flip aug:   CV F1={no_aug_cv['cv_f1_mean']:.4f} | Test Fine={no_aug_ev['fine_acc']:.4f} | Test Meaning={no_aug_ev['meaning_acc']:.4f}",
        f"With flip aug: CV F1={winner['cv']['cv_f1_mean']:.4f} | Test Fine={winner_ev['fine_acc']:.4f} | Test Meaning={winner_ev['meaning_acc']:.4f}",
        "",
        "--- FINE-GRAINED HAGRID CLASSIFICATION REPORT ---",
        classification_report(y_test_fine, winner_ev["pred_fine"], labels=TARGET_CLASSES, zero_division=0),
        "--- MAPPED CAREGESTURE REQUEST CLASSIFICATION REPORT ---",
        classification_report(y_test_meaning, winner_ev["pred_meaning"], labels=MEANING_CLASSES, zero_division=0),
        "--- OOD REJECTION TEST (UNUSED HAGRID CLASSES) ---",
        ood_text,
        "",
        "--- BACKUP V1 BASELINES (NOTE: DIFFERENT 6-CLASS RANDOM SPLIT) ---",
        *v1_lines,
        "",
        "DISCLAIMER: Trained on public HaGRID webcam photos only. NOT validated for clinical or safety-critical patient care.",
    ]
    REPORT_PATH.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("\n" + "\n".join(report_lines))
    print(
        f"\nSaved:\n  {BEST_MODEL_PATH}\n  {CONFIG_PATH}\n  {COMPARISON_CSV}\n"
        f"  {REPORT_PATH}\n  {FINE_CM_PATH}\n  {MEANING_CM_PATH}\n  {OOD_PLOT_PATH}"
    )


if __name__ == "__main__":
    main()
