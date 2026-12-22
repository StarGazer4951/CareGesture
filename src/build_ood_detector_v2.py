"""Build, benchmark, and calibrate a standalone distance-based OOD detector for v2.

Important design guarantees:
- Does NOT modify or overwrite `models/caregesture_v2_best.pkl` or any v1 files.
- Uses the exact 101-feature representation from `models/caregesture_v2_best.pkl`.
- Evaluates:
  1. `global_knn`              (101D standardized Euclidean k-NN)
  2. `class_knn`               (101D standardized class-conditional Euclidean k-NN)
  3. `class_knn_cosine`        (101D standardized class-conditional Cosine k-NN)
  4. `class_mahalanobis_lw`    (101D Ledoit-Wolf class-specific Mahalanobis)
  5. `class_mahalanobis_shared`(101D shared pooled Ledoit-Wolf Mahalanobis)
  6. `class_mahalanobis_pca`   (PCA-95% Ledoit-Wolf class-specific Mahalanobis)
  7. `geom38_mahalanobis_lw`   (38D geometric-feature Ledoit-Wolf Mahalanobis)
  8. `geom38_class_knn_cosine` (38D geometric-feature class-conditional Cosine k-NN)
  9. `geom38_class_max_z`      (38D max |z-score| within predicted class)
- Calibrates **per-class** rejection thresholds strictly from out-of-fold
  (OOF) scores on subject-separated 5-fold StratifiedGroupKFold over
  `dataset/train_v2.csv` (with horizontal-flip augmentation strictly inside
  each training fold).
- Never uses `test_v2.csv` or unused HaGRID OOD classes to fit or choose thresholds.

Saves:
- models/caregesture_v2_ood.pkl
- reports/ood_detector_v2_comparison.csv
- reports/ood_detector_v2_report.txt
- reports/ood_detector_v2_tradeoff.png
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
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from feature_utils import (
    GEOM_FEATURE_COLUMNS,
    NORM_LANDMARK_COLUMNS,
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

TRAIN_V2_CSV = DATASET_DIR / "train_v2.csv"
TRAIN_V2_AUG_CSV = DATASET_DIR / "train_v2_aug.csv"
TEST_V2_CSV = DATASET_DIR / "test_v2.csv"
ANNOTATIONS_PATH = DATASET_DIR / "annotations.json"
LANDMARKER_PATH = PROJECT_ROOT / "hand_landmarker.task"
V2_MODEL_PATH = MODELS_DIR / "caregesture_v2_best.pkl"
OOD_MODEL_PATH = MODELS_DIR / "caregesture_v2_ood.pkl"
OOD_EVAL_CSV = DATASET_DIR / "ood_eval_v2.csv"

OOD_COMP_CSV = REPORTS_DIR / "ood_detector_v2_comparison.csv"
OOD_REPORT_TXT = REPORTS_DIR / "ood_detector_v2_report.txt"
OOD_PLOT_PNG = REPORTS_DIR / "ood_detector_v2_tradeoff.png"

OOD_CLASSES = ["one", "four", "peace", "ok", "rock", "point", "mute"]
OOD_MAX_PER_CLASS = 40
CONFIDENCE_THRESHOLD = 0.60
KNN_K = 5
# Calibrated strictly from OOF validation in-distribution percentile per class
DEFAULT_PERCENTILE = 95
EVAL_PERCENTILES = [90, 95, 97, 98, 99]


def flip_augment_101(df: pd.DataFrame, feature_cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    X_orig = df[feature_cols].to_numpy(dtype=np.float64)
    y_orig = df["label"].to_numpy()
    norm_vals = df[NORM_LANDMARK_COLUMNS].to_numpy(dtype=np.float64)

    flipped_rows = []
    for vals in norm_vals:
        fcoords = flip_normalized_landmarks_x(unflatten_grouped(vals))
        row = flatten_grouped(fcoords) + compute_geometric_features(fcoords)
        flipped_rows.append(row)

    X_flip = np.asarray(flipped_rows, dtype=np.float64)
    return np.vstack([X_orig, X_flip]), np.concatenate([y_orig, y_orig])


class DistanceOODBundle:
    """Fit and score distance-based OOD methods on 101D (or 38D geom slice)."""

    def __init__(self, method: str, feat_indices: list[int], k: int = KNN_K):
        self.method = method
        self.feat_indices = feat_indices
        self.k = k
        self.scaler = StandardScaler()
        self.pca: PCA | None = None
        self.classes: list[str] = []
        self.global_nn: NearestNeighbors | None = None
        self.class_nn: dict[str, NearestNeighbors] = {}
        self.class_means: dict[str, np.ndarray] = {}
        self.class_stds: dict[str, np.ndarray] = {}
        self.class_prec: dict[str, np.ndarray] = {}
        self.shared_prec: np.ndarray | None = None

    def _slice(self, X: np.ndarray) -> np.ndarray:
        return X[:, self.feat_indices]

    def _transform(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        Xs = self._slice(X)
        if self.method == "geom38_class_max_z":
            return Xs  # per-class standardization handles scaling
        Z = self.scaler.fit_transform(Xs) if fit else self.scaler.transform(Xs)
        if self.method == "class_mahalanobis_pca":
            if fit:
                self.pca = PCA(n_components=0.95, random_state=42)
                return self.pca.fit_transform(Z)
            assert self.pca is not None
            return self.pca.transform(Z)
        return Z

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DistanceOODBundle":
        Z = self._transform(X, fit=True)
        self.classes = sorted(set(y.tolist()))

        if self.method == "global_knn":
            self.global_nn = NearestNeighbors(n_neighbors=self.k, metric="euclidean").fit(Z)
            return self

        if self.method in ("class_knn", "class_knn_cosine", "geom38_class_knn_cosine"):
            metric = "cosine" if "cosine" in self.method else "euclidean"
            for cls in self.classes:
                Zc = Z[y == cls]
                k_use = min(self.k, len(Zc))
                self.class_nn[cls] = NearestNeighbors(n_neighbors=k_use, metric=metric).fit(Zc)
            return self

        if self.method in ("class_mahalanobis_lw", "class_mahalanobis_pca", "geom38_mahalanobis_lw"):
            for cls in self.classes:
                Zc = Z[y == cls]
                lw = LedoitWolf().fit(Zc)
                self.class_means[cls] = lw.location_
                self.class_prec[cls] = lw.precision_
            return self

        if self.method == "class_mahalanobis_shared":
            residuals = []
            for cls in self.classes:
                Zc = Z[y == cls]
                mu = Zc.mean(axis=0)
                self.class_means[cls] = mu
                residuals.append(Zc - mu)
            lw = LedoitWolf(assume_centered=True).fit(np.vstack(residuals))
            self.shared_prec = lw.precision_
            return self

        if self.method == "geom38_class_max_z":
            # Robust shrinkage std floor avoids exploding z-scores on tight joints
            global_std = np.maximum(Z.std(axis=0), 1e-4)
            for cls in self.classes:
                Zc = Z[y == cls]
                self.class_means[cls] = Zc.mean(axis=0)
                # Shrink class std mildly toward 0.15 * global_std for stability
                self.class_stds[cls] = np.maximum(Zc.std(axis=0), 0.15 * global_std)
            return self

        raise ValueError(f"Unknown OOD method: {self.method}")

    def score(self, X: np.ndarray, pred_classes: np.ndarray | list[str]) -> np.ndarray:
        Z = self._transform(X, fit=False)
        n = Z.shape[0]
        scores = np.zeros(n, dtype=np.float64)

        if self.method == "global_knn":
            assert self.global_nn is not None
            dists, _ = self.global_nn.kneighbors(Z)
            return dists.mean(axis=1)

        if self.method in ("class_knn", "class_knn_cosine", "geom38_class_knn_cosine"):
            for i in range(n):
                cls = str(pred_classes[i])
                dists, _ = self.class_nn[cls].kneighbors(Z[i : i + 1])
                scores[i] = float(dists.mean())
            return scores

        if self.method in ("class_mahalanobis_lw", "class_mahalanobis_pca", "geom38_mahalanobis_lw"):
            for i in range(n):
                cls = str(pred_classes[i])
                diff = Z[i] - self.class_means[cls]
                d2 = float(diff @ self.class_prec[cls] @ diff)
                scores[i] = math.sqrt(max(0.0, d2))
            return scores

        if self.method == "class_mahalanobis_shared":
            assert self.shared_prec is not None
            for i in range(n):
                cls = str(pred_classes[i])
                diff = Z[i] - self.class_means[cls]
                d2 = float(diff @ self.shared_prec @ diff)
                scores[i] = math.sqrt(max(0.0, d2))
            return scores

        if self.method == "geom38_class_max_z":
            for i in range(n):
                cls = str(pred_classes[i])
                z = np.abs(Z[i] - self.class_means[cls]) / self.class_stds[cls]
                # Mean of top-3 absolute z-scores resists single-frame jitter
                top3 = np.sort(z)[-3:]
                scores[i] = float(np.mean(top3))
            return scores

        raise ValueError(f"Unknown OOD method: {self.method}")


def extract_or_load_ood_dataset(feature_cols: list[str], include_geometry: bool) -> pd.DataFrame:
    if OOD_EVAL_CSV.exists():
        df = pd.read_csv(OOD_EVAL_CSV)
        if all(c in df.columns for c in feature_cols) and set(OOD_CLASSES).issubset(set(df["ood_label"].unique())):
            print(f"Loaded cached OOD evaluation dataset: {OOD_EVAL_CSV} ({len(df)} rows)")
            return df
    raise FileNotFoundError(f"Expected cached OOD dataset at {OOD_EVAL_CSV}")


def normalize_by_class_thresholds(
    scores: np.ndarray,
    pred_classes: np.ndarray,
    class_thresholds: dict[str, float],
) -> np.ndarray:
    """Return ratio score / threshold[pred_class] (>1.0 means rejected as OOD)."""
    return np.array(
        [scores[i] / max(class_thresholds[str(pred_classes[i])], 1e-8) for i in range(len(scores))],
        dtype=np.float64,
    )


def save_detector_dict(
    det: DistanceOODBundle,
    class_thresholds: dict[str, float],
    global_threshold: float,
    oof_stats: dict,
    feature_cols: list[str],
    v2_model_name: str,
) -> dict:
    return {
        "method": det.method,
        "feat_indices": det.feat_indices,
        "feature_columns": feature_cols,
        "k": det.k,
        "scaler": det.scaler,
        "pca": det.pca,
        "classes": det.classes,
        "global_nn": det.global_nn,
        "class_nn": det.class_nn,
        "class_means": det.class_means,
        "class_stds": det.class_stds,
        "class_prec": det.class_prec,
        "shared_prec": det.shared_prec,
        "class_thresholds": class_thresholds,
        "threshold": float(global_threshold),
        "calibration_mode": "per_class_oof_percentile",
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "oof_stats": oof_stats,
        "v2_model_name": v2_model_name,
    }


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load frozen v2 model bundle (READ-ONLY)
    v2_bundle = joblib.load(V2_MODEL_PATH)
    pipeline = v2_bundle["pipeline"]
    feature_cols: list[str] = list(v2_bundle["feature_columns"])
    include_geometry: bool = bool(v2_bundle["include_geometry"])
    classes: list[str] = list(v2_bundle["classes"])

    all_idx = list(range(len(feature_cols)))
    geom_idx = [feature_cols.index(c) for c in GEOM_FEATURE_COLUMNS]

    train_df = pd.read_csv(TRAIN_V2_CSV)
    train_aug_df = pd.read_csv(TRAIN_V2_AUG_CSV)
    test_df = pd.read_csv(TEST_V2_CSV)
    ood_df = extract_or_load_ood_dataset(feature_cols, include_geometry)

    assert set(train_df["user_id"]).isdisjoint(set(test_df["user_id"]))

    # Precompute frozen v2 model predictions
    X_test = test_df[feature_cols].to_numpy(dtype=np.float64)
    y_test_meaning = test_df["meaning"].to_numpy()
    test_proba = pipeline.predict_proba(test_df[feature_cols])
    test_pred_fine = np.array([classes[int(np.argmax(p))] for p in test_proba])
    test_pred_meaning = np.array([map_probabilities_to_meanings(classes, p)[1] for p in test_proba])
    test_meaning_conf = np.array([map_probabilities_to_meanings(classes, p)[2] for p in test_proba])

    X_ood = ood_df[feature_cols].to_numpy(dtype=np.float64)
    y_ood_label = ood_df["ood_label"].to_numpy()
    ood_proba = pipeline.predict_proba(ood_df[feature_cols])
    ood_pred_fine = np.array([classes[int(np.argmax(p))] for p in ood_proba])
    ood_pred_meaning = np.array([map_probabilities_to_meanings(classes, p)[1] for p in ood_proba])
    ood_meaning_conf = np.array([map_probabilities_to_meanings(classes, p)[2] for p in ood_proba])

    active_test_mask = y_test_meaning != "neutral"
    neutral_test_mask = y_test_meaning == "neutral"
    ood_hard_mask = (ood_pred_meaning != "neutral") & (ood_meaning_conf >= CONFIDENCE_THRESHOLD)

    # Confidence-only baseline
    conf_auroc_all = float(roc_auc_score(
        np.concatenate([np.zeros(len(test_meaning_conf)), np.ones(len(ood_meaning_conf))]),
        np.concatenate([1.0 - test_meaning_conf, 1.0 - ood_meaning_conf]),
    ))
    base_id_kept = float(np.mean(
        (test_pred_meaning[active_test_mask] == y_test_meaning[active_test_mask])
        & (test_meaning_conf[active_test_mask] >= CONFIDENCE_THRESHOLD)
    ))
    base_ood_rej = float(np.mean((ood_pred_meaning == "neutral") | (ood_meaning_conf < CONFIDENCE_THRESHOLD)))

    # Precompute subject-separated 5-fold splits on train_v2.csv (in-fold flip aug)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(sgkf.split(train_df[feature_cols], train_df["label"], groups=train_df["user_id"]))
    pfolds = []
    for tr_idx, va_idx in folds:
        fold_tr, fold_va = train_df.iloc[tr_idx], train_df.iloc[va_idx]
        assert set(fold_tr["user_id"]).isdisjoint(set(fold_va["user_id"]))
        Xt, yt = flip_augment_101(fold_tr, feature_cols)
        pfolds.append((Xt, yt, fold_va[feature_cols].to_numpy(dtype=np.float64), fold_va["label"].to_numpy()))

    X_train_aug = train_aug_df[feature_cols].to_numpy(dtype=np.float64)
    y_train_aug = train_aug_df["label"].to_numpy()

    method_specs = [
        ("global_knn", all_idx),
        ("class_knn", all_idx),
        ("class_knn_cosine", all_idx),
        ("class_mahalanobis_lw", all_idx),
        ("class_mahalanobis_shared", all_idx),
        ("class_mahalanobis_pca", all_idx),
        ("geom38_mahalanobis_lw", geom_idx),
        ("geom38_class_knn_cosine", geom_idx),
        ("geom38_class_max_z", geom_idx),
    ]

    comp_rows = []
    artifacts = {}

    print("\n=== BENCHMARKING 9 OOD METHODS (PER-CLASS THRESHOLDS CALIBRATED ON OOF TRAIN ONLY) ===")
    for method, idxs in method_specs:
        oof_by_cls: dict[str, list[np.ndarray]] = {c: [] for c in classes}
        oof_all = []
        for Xt, yt, Xv, yv in pfolds:
            dfold = DistanceOODBundle(method=method, feat_indices=idxs, k=KNN_K).fit(Xt, yt)
            sc = dfold.score(Xv, yv)
            oof_all.append(sc)
            for c in classes:
                mk = yv == c
                if mk.any():
                    oof_by_cls[c].append(sc[mk])
        oof_all_arr = np.concatenate(oof_all)
        oof_cls_arr = {c: np.concatenate(oof_by_cls[c]) for c in classes}

        det_full = DistanceOODBundle(method=method, feat_indices=idxs, k=KNN_K).fit(X_train_aug, y_train_aug)
        test_sc = det_full.score(X_test, test_pred_fine)
        ood_sc = det_full.score(X_ood, ood_pred_fine)

        # Compute per-class P95 ratios for threshold-free normalized AUROC
        cls_th_95 = {c: float(np.percentile(oof_cls_arr[c], 95)) for c in classes}
        test_ratio = normalize_by_class_thresholds(test_sc, test_pred_fine, cls_th_95)
        ood_ratio = normalize_by_class_thresholds(ood_sc, ood_pred_fine, cls_th_95)

        auroc_all = float(roc_auc_score(
            np.concatenate([np.zeros(len(test_ratio)), np.ones(len(ood_ratio))]),
            np.concatenate([test_ratio, ood_ratio]),
        ))
        auroc_hard = float(roc_auc_score(
            np.concatenate([np.zeros(int(active_test_mask.sum())), np.ones(int(ood_hard_mask.sum()))]),
            np.concatenate([test_ratio[active_test_mask], ood_ratio[ood_hard_mask]]),
        ))

        artifacts[method] = {
            "det": det_full,
            "oof_all": oof_all_arr,
            "oof_cls": oof_cls_arr,
            "test_sc": test_sc,
            "ood_sc": ood_sc,
            "auroc_all": auroc_all,
            "auroc_hard": auroc_hard,
        }

        print(f"\n{method:26s} | AUROC(all)={auroc_all:.4f} | AUROC(hard)={auroc_hard:.4f}")
        for pct in EVAL_PERCENTILES:
            cls_th = {c: float(np.percentile(oof_cls_arr[c], pct)) for c in classes}
            t_rat = normalize_by_class_thresholds(test_sc, test_pred_fine, cls_th)
            o_rat = normalize_by_class_thresholds(ood_sc, ood_pred_fine, cls_th)

            id_kept = float(np.mean(
                (test_pred_meaning[active_test_mask] == y_test_meaning[active_test_mask])
                & (test_meaning_conf[active_test_mask] >= CONFIDENCE_THRESHOLD)
                & (t_rat[active_test_mask] <= 1.0)
            ))
            id_rej = float(np.mean(
                (test_meaning_conf[active_test_mask] < CONFIDENCE_THRESHOLD)
                | (t_rat[active_test_mask] > 1.0)
            ))
            neut_fpr = float(np.mean(
                (test_pred_meaning[neutral_test_mask] != "neutral")
                & (test_meaning_conf[neutral_test_mask] >= CONFIDENCE_THRESHOLD)
                & (t_rat[neutral_test_mask] <= 1.0)
            ))
            ood_rej = float(np.mean(
                (ood_pred_meaning == "neutral")
                | (ood_meaning_conf < CONFIDENCE_THRESHOLD)
                | (o_rat > 1.0)
            ))
            four_mask = y_ood_label == "four"
            four_rej = float(np.mean(
                (ood_pred_meaning[four_mask] == "neutral")
                | (ood_meaning_conf[four_mask] < CONFIDENCE_THRESHOLD)
                | (o_rat[four_mask] > 1.0)
            ))
            print(
                f"  P{pct:2d} | ID kept={id_kept*100:5.1f}% (rej={id_rej*100:4.1f}%) | "
                f"NeutFPR={neut_fpr*100:4.1f}% | OOD rej={ood_rej*100:5.1f}% (four={four_rej*100:5.1f}%)"
            )
            comp_rows.append({
                "method": method,
                "oof_percentile": pct,
                "auroc_all": round(auroc_all, 4),
                "auroc_hard_ood": round(auroc_hard, 4),
                "id_active_correct_kept": round(id_kept, 4),
                "id_active_rejected": round(id_rej, 4),
                "neutral_fpr": round(neut_fpr, 4),
                "ood_rejection_rate": round(ood_rej, 4),
                "ood_false_alert_rate": round(1.0 - ood_rej, 4),
                "four_rejection_rate": round(four_rej, 4),
            })

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OOD_COMP_CSV, index=False)

    # Select winning method by threshold-free AUROC on hard OOD false alerts
    best_method = max(artifacts.keys(), key=lambda m: artifacts[m]["auroc_hard"])
    best_art = artifacts[best_method]
    best_cls_th = {c: float(np.percentile(best_art["oof_cls"][c], DEFAULT_PERCENTILE)) for c in classes}
    best_global_th = float(np.percentile(best_art["oof_all"], DEFAULT_PERCENTILE))

    test_rat_best = normalize_by_class_thresholds(best_art["test_sc"], test_pred_fine, best_cls_th)
    ood_rat_best = normalize_by_class_thresholds(best_art["ood_sc"], ood_pred_fine, best_cls_th)

    # Save standalone OOD detector bundle (DO NOT modify caregesture_v2_best.pkl)
    oof_stats = {
        "calibration_percentile": DEFAULT_PERCENTILE,
        "auroc_all": best_art["auroc_all"],
        "auroc_hard_ood": best_art["auroc_hard"],
        "per_class_percentiles": {
            c: {str(p): float(np.percentile(best_art["oof_cls"][c], p)) for p in EVAL_PERCENTILES}
            for c in classes
        },
        "global_percentiles": {
            str(p): float(np.percentile(best_art["oof_all"], p)) for p in EVAL_PERCENTILES
        },
    }
    saved_dict = save_detector_dict(
        best_art["det"], best_cls_th, best_global_th, oof_stats, feature_cols, v2_bundle["model_name"]
    )
    joblib.dump(saved_dict, OOD_MODEL_PATH)

    # Per-class OOD breakdown helper
    def per_class_ood_summary(pct: int) -> str:
        cth = {c: float(np.percentile(best_art["oof_cls"][c], pct)) for c in classes}
        orat = normalize_by_class_thresholds(best_art["ood_sc"], ood_pred_fine, cth)
        lines = []
        for cls_name in OOD_CLASSES:
            mask = y_ood_label == cls_name
            nc = int(mask.sum())
            rn = int(np.sum(ood_pred_meaning[mask] == "neutral"))
            rc = int(np.sum((ood_pred_meaning[mask] != "neutral") & (ood_meaning_conf[mask] < CONFIDENCE_THRESHOLD)))
            ro = int(np.sum((ood_pred_meaning[mask] != "neutral") & (ood_meaning_conf[mask] >= CONFIDENCE_THRESHOLD) & (orat[mask] > 1.0)))
            fa_mask = mask & (ood_pred_meaning != "neutral") & (ood_meaning_conf >= CONFIDENCE_THRESHOLD) & (orat <= 1.0)
            fa = int(fa_mask.sum())
            tg = pd.Series(ood_pred_meaning[fa_mask]).value_counts().head(2).to_dict() if fa else {}
            lines.append(
                f"  {cls_name:7s}: n={nc:2d} | rejected={(nc-fa)/nc*100:5.1f}% "
                f"(neut={rn:2d}, lowconf={rc:2d}, ood={ro:2d}) | false_alert={fa:2d} {tg}"
            )
        return "\n".join(lines)

    # Per-meaning ID retention at P95
    id_lines = []
    for m in sorted(set(y_test_meaning)):
        mask = y_test_meaning == m
        nm = int(mask.sum())
        if m == "neutral":
            safe = int(np.sum((test_pred_meaning[mask] == "neutral") | (test_meaning_conf[mask] < CONFIDENCE_THRESHOLD) | (test_rat_best[mask] > 1.0)))
            id_lines.append(f"  {m:15s}: {safe:2d}/{nm:2d} ({safe/nm*100:5.1f}%) safely non-alerting (FPR={(nm-safe)/nm*100:.1f}%)")
        else:
            ok = int(np.sum((test_pred_meaning[mask] == m) & (test_meaning_conf[mask] >= CONFIDENCE_THRESHOLD) & (test_rat_best[mask] <= 1.0)))
            rej = int(np.sum((test_meaning_conf[mask] < CONFIDENCE_THRESHOLD) | (test_rat_best[mask] > 1.0)))
            id_lines.append(f"  {m:15s}: {ok:2d}/{nm:2d} ({ok/nm*100:5.1f}%) kept | {rej:2d} rejected as UNCERTAIN")

    # Plot trade-off curve (top 6 clearest methods + baseline)
    plot_methods = [
        "class_knn", "class_knn_cosine", "class_mahalanobis_lw",
        "class_mahalanobis_pca", "geom38_mahalanobis_lw", "geom38_class_max_z",
    ]
    fig, ax = plt.subplots(figsize=(9, 6))
    for method in plot_methods:
        sub = comp_df[comp_df["method"] == method]
        ax.plot(
            sub["id_active_correct_kept"] * 100,
            sub["ood_rejection_rate"] * 100,
            marker="o",
            label=f"{method} (AUROC_hard={sub['auroc_hard_ood'].iloc[0]:.3f})",
        )
    ax.scatter(
        [base_id_kept * 100], [base_ood_rej * 100],
        marker="X", s=140, color="black", zorder=5,
        label="Baseline (60% conf only)",
    )
    ax.set_xlabel("Active ID Test Gestures Correctly Kept (%)")
    ax.set_ylabel("Unused HaGRID OOD Rejection Rate (%)")
    ax.set_title("CareGesture v2 Per-Class OOD Trade-off (Calibrated on OOF Train Only)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.2, loc="lower left")
    fig.tight_layout()
    fig.savefig(OOD_PLOT_PNG, dpi=150)
    plt.close(fig)

    p95 = comp_df[(comp_df["method"] == best_method) & (comp_df["oof_percentile"] == 95)].iloc[0]
    p97 = comp_df[(comp_df["method"] == best_method) & (comp_df["oof_percentile"] == 97)].iloc[0]
    p99 = comp_df[(comp_df["method"] == best_method) & (comp_df["oof_percentile"] == 99)].iloc[0]

    report_lines = [
        "=== CAREGESTURE V2 DISTANCE-BASED OOD DETECTOR REPORT ===",
        f"Standalone detector saved to: {OOD_MODEL_PATH}",
        f"Existing v2 model untouched:  {V2_MODEL_PATH}",
        f"Selected method (by AUROC on hard OOD): {best_method}",
        f"Calibration: per-class OOF percentiles from 5-fold StratifiedGroupKFold on train_v2.csv",
        f"Default saved percentile: P{DEFAULT_PERCENTILE}",
        f"AUROC (all test vs all OOD): {best_art['auroc_all']:.4f}",
        f"AUROC (active test vs hard >=60% OOD false alerts): {best_art['auroc_hard']:.4f}",
        "",
        "--- BASELINE (CONFIDENCE >= 60% ONLY, NO DISTANCE OOD) ---",
        f"Confidence-only AUROC (all): {conf_auroc_all:.4f}",
        f"Active ID test correct kept: {base_id_kept*100:.1f}%",
        f"Unused HaGRID OOD rejected:  {base_ood_rej*100:.1f}% | False alerts: {(1-base_ood_rej)*100:.1f}% (n={len(ood_df)})",
        "",
        "--- WINNER PER-CLASS THRESHOLDS (OOF P95) ---",
        *[f"  {c:11s}: {best_cls_th[c]:.4f}" for c in classes],
        "",
        "--- WINNER TRADE-OFF ACROSS OOF PERCENTILES ---",
        f"P95: ID kept={p95['id_active_correct_kept']*100:.1f}% | NeutFPR={p95['neutral_fpr']*100:.1f}% | OOD rej={p95['ood_rejection_rate']*100:.1f}% (four={p95['four_rejection_rate']*100:.1f}%)",
        f"P97: ID kept={p97['id_active_correct_kept']*100:.1f}% | NeutFPR={p97['neutral_fpr']*100:.1f}% | OOD rej={p97['ood_rejection_rate']*100:.1f}% (four={p97['four_rejection_rate']*100:.1f}%)",
        f"P99: ID kept={p99['id_active_correct_kept']*100:.1f}% | NeutFPR={p99['neutral_fpr']*100:.1f}% | OOD rej={p99['ood_rejection_rate']*100:.1f}% (four={p99['four_rejection_rate']*100:.1f}%)",
        "",
        f"--- PER-MEANING ID TEST RETENTION ({best_method}, OOF P95) ---",
        *id_lines,
        "",
        f"--- PER-CLASS OOD REJECTION ({best_method}, OOF P95) ---",
        per_class_ood_summary(95),
        "",
        f"--- PER-CLASS OOD REJECTION ({best_method}, OOF P97) ---",
        per_class_ood_summary(97),
        "",
        "DISCLAIMER: Trained and evaluated on public HaGRID photos only. NOT safe or validated for clinical use.",
    ]
    OOD_REPORT_TXT.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(report_lines))


if __name__ == "__main__":
    main()
