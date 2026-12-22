# CareGesture

**Real-Time Hand Gesture Recognition System for Patient–Caregiver Communication**

CareGesture is an academic prototype that lets patients who have difficulty speaking send common bedside requests using simple hand gestures detected via a standard webcam. Confirmed gestures are validated against an out-of-distribution (OOD) detector, stored persistently in SQLite, and delivered in real time to a mobile-friendly caregiver dashboard over a local Wi-Fi network.

> **Disclaimer:** CareGesture is a **college academic prototype** trained solely on public HaGRID webcam photographs. It is **not** clinically validated and must **not** be used for real medical or safety-critical patient care.

---

## Table of Contents

1. [Problem Statement & Objectives](#1-problem-statement--objectives)
2. [Features & Supported Gestures](#2-features--supported-gestures)
3. [System Architecture & Workflow](#3-system-architecture--workflow)
4. [Technologies & Libraries](#4-technologies--libraries)
5. [Project Folder Structure](#5-project-folder-structure)
6. [Machine Learning Pipeline](#6-machine-learning-pipeline)
7. [Actual Evaluation Results](#7-actual-evaluation-results)
8. [SQLite Database & Request Lifecycle](#8-sqlite-database--request-lifecycle)
9. [Installation Instructions](#9-installation-instructions)
10. [Running CareGesture (Laptop & Mobile)](#10-running-caregesture-laptop--mobile)
11. [Known Limitations](#11-known-limitations)
12. [Future Work](#12-future-work)
13. [Missing Information to Add Before Submission](#13-missing-information-to-add-before-submission)

---

## 1. Problem Statement & Objectives

### Problem Statement
Hospitalized or mobility-impaired patients who cannot speak easily often rely on basic call bells that convey no information about *what* they need. Caregivers must walk to the bedside just to determine whether the patient needs water, food, discomfort relief, or urgent assistance.

### Objectives
- Recognize six essential patient requests plus a neutral/no-gesture state from a standard laptop webcam using only public data (**HaGRID** — no manual webcam recording required).
- Generalize across hand positions, camera distances, and left/right hands via **wrist-relative, scale-invariant normalization** and **geometric feature engineering**.
- Minimize false caregiver alerts using **distance-based OOD rejection**, **confidence gating**, **10-frame majority voting**, and a **0.5-second confirmation hold**.
- Persist patient requests in **SQLite** and display them on a responsive **Streamlit** caregiver dashboard accessible from both laptop and mobile devices on the same Wi-Fi network.
- Evaluate honestly using **subject-separated cross-validation** and **unused-gesture OOD testing**.

---

## 2. Features & Supported Gestures

### Key Features
- **Real-time hand tracking:** MediaPipe `HandLandmarker` (`hand_landmarker.task`) with mirrored preview and skeleton overlay.
- **Fine-grained classification + meaning aggregation:** Trains on 9 individual HaGRID classes and aggregates probabilities to the 7 CareGesture meanings after prediction (e.g., `P(help) = P(palm) + P(stop)`).
- **Multi-layer false-alert protection:**
  - `no_gesture` neutral class
  - `geom38_class_knn_cosine` distance-based OOD detector (per-class OOF `P95` threshold)
  - 60% minimum aggregated confidence threshold
  - 10-frame rolling window with majority voting
  - 0.5-second stability hold timer
  - 8-second per-gesture cooldown before inserting duplicate rows into SQLite
- **Caregiver Dashboard (`src/dashboard.py`):**
  - Dark charcoal premium SaaS theme with almost-black sidebar and neon-lime (`#A3E635`) primary accent.
  - 4 pages: **Overview**, **Patient Requests**, **Request History**, and **Settings**.
  - Status badges: **Pending** (amber), **Acknowledged** (blue), **Completed** (lime/green).
  - Deduplicated incoming-request notifications (one-time toast, dismissible banner, `NEW` card highlight, and optional opt-in single gentle Web Audio chime).
  - Live webcam detector heartbeat (`Cam Online` / `Cam Offline` / `Manual Mode`).
  - Expandable **Manual Testing Panel** for demonstrating the workflow without a webcam.
  - CSV export for filtered request history.
- **Reliability:** SQLite WAL mode with `BEGIN IMMEDIATE` atomic cooldown checks, transient webcam read retries, atomic JSON heartbeat writes, graceful DB error handling, and clean shutdown on `q` or `Ctrl+C`.

### Supported Gesture Mappings

| HaGRID Class Folder | CareGesture Meaning | Dashboard Label | Intended Meaning |
|---|---|---|---|
| `palm` | `help` | **Help** | Immediate assistance requested |
| `stop` | `help` | **Help** | Immediate assistance requested |
| `call` | `call_caregiver` | **Call caregiver** | Please visit patient bedside |
| `like` | `comfort` | **Comfort** | Patient feels comfortable |
| `dislike` | `discomfort` | **Discomfort** | Patient reports discomfort / pain |
| `fist` | `food` | **Food** | Meal or nutrition requested |
| `three` | `water` | **Water** | Hydration / water requested |
| `three2` | `water` | **Water** | Hydration / water requested |
| `no_gesture` | `neutral` | *(Rejected: `NO GESTURE`)* | Resting / idle hand (no alert) |

*Note:* During inference, low-confidence (`< 60%`) or out-of-distribution hands display **`UNCERTAIN`** and are not logged as caregiver requests.

---

## 3. System Architecture & Workflow

```mermaid
flowchart LR
    A["Patient Hand Gesture"] --> B["Laptop Webcam<br/>(OpenCV)"]
    B --> C["MediaPipe HandLandmarker<br/>(21 3D landmarks, unflipped)"]
    C --> D["feature_utils.py<br/>(101D normalized + geom features)"]
    D --> E["RBF-SVM Classifier<br/>(models/caregesture_v2_best.pkl)"]
    D --> F["OOD Detector<br/>(models/caregesture_v2_ood.pkl)"]
    E --> G["Stability Gate<br/>(10-frame vote, >=60% conf,<br/>OOF P95 OOD, 0.5s hold)"]
    F --> G
    G -->|"Confirmed request<br/>(8s cooldown)"| H["SQLite (WAL)<br/>data/caregesture_requests.db"]
    G -.->|"Heartbeat ~2s"| I["data/webcam_status.json"]
    H <--> J["Streamlit Dashboard<br/>(src/dashboard.py, 2s sync)"]
    I --> J
    J --> K["Caregiver Browser<br/>(Laptop / Mobile LAN)"]
```

### Patient-to-Caregiver Workflow
1. **Patient gesture:** Patient holds one of the supported hand gestures in front of the laptop webcam.
2. **Detection:** MediaPipe extracts 21 `(x, y, z)` landmarks from the **unflipped** frame (matching training orientation); the preview window is mirrored *after* detection so display text remains readable.
3. **Feature extraction:** `src/feature_utils.py` computes the 101-feature representation (63 wrist-relative, scale-invariant coordinates + 38 geometric features).
4. **Classification & aggregation:** The frozen calibrated RBF-SVM predicts probabilities over 9 fine-grained HaGRID classes, which are summed into the 7 CareGesture meanings.
5. **Validation:** The gesture must be non-neutral, pass the per-class OOD gate (`ood_ratio <= 1.0`), achieve `>= 60%` confidence, win the 10-frame majority vote, and hold steady for `>= 0.5 s`.
6. **Persistence:** `src/live_prediction_v2.py` calls `request_db.create_request(...)`, which atomically checks the 8-second per-gesture cooldown and inserts a `Pending` row into SQLite.
7. **Notification:** The caregiver dashboard refreshes every 2 seconds (configurable `1–10s`), highlights the new request with a `NEW` badge, displays a dismissible banner + one-time toast (and optional single chime if enabled).
8. **Response:** The caregiver clicks **Acknowledge** (`Pending → Acknowledged`) and then **Complete** (`Acknowledged → Completed`).
9. **Audit trail:** Completed requests remain permanently stored in SQLite and are searchable/exportable on **Request History**.

---

## 4. Technologies & Libraries

| Category | Technology / Version (from `.venv` / `requirements.txt`) | Purpose |
|---|---|---|
| Language | **Python 3.13.4** | Core application runtime |
| Computer Vision | `opencv-python==5.1.0.95`, `mediapipe==1.5.0` | Webcam capture, drawing, 21-landmark detection |
| Data & Numerics | `numpy==2.5.5`, `pandas==3.1.2`, `scipy==1.18.1` | Feature arrays, CSV pipelines, statistics |
| Machine Learning | `scikit-learn==1.10.0`, `joblib==1.6.0` | Classifiers, scaling, CV, calibration, k-NN OOD, serialization |
| Visualization | `matplotlib==3.11.2` | Evaluation confusion matrices & OOD trade-off plots |
| Dashboard | `streamlit==1.68.0` | Multi-page dark-theme caregiver web console |
| Persistence | Python built-in `sqlite3` (WAL mode) | Local concurrent request storage |
| Model Asset | `hand_landmarker.task` (~7.8 MB) | Pre-trained MediaPipe Hand Landmarker model |

---

## 5. Project Folder Structure

All original **v1** scripts, CSVs, and models are preserved as backups alongside the active **v2** pipeline.

```text
CareGesture/
├── .streamlit/
│   └── config.toml                 # Dark theme + neon-lime primaryColor (#A3E635)
├── data/
│   ├── caregesture_requests.db     # SQLite database (WAL mode, persistent requests)
│   └── webcam_status.json          # Atomic webcam detector heartbeat file
├── dataset/                        # HaGRID subset (34 class folders x 100 .jpg = 3,400 images)
│   ├── annotations.json            # Full HaGRID annotations (bboxes, labels, user_id, landmarks)
│   ├── minimal-annotations.json    # Stripped HaGRID metadata (unused)
│   ├── exported_images.json        # Image UUID lists per class (unused)
│   ├── caregesture_v2_raw.csv      # [v2] 861 extracted rows (raw + norm + geom + metadata)
│   ├── train_v2.csv                # [v2] 689 unaugmented training rows (596 unique users)
│   ├── train_v2_aug.csv            # [v2] 1,378 rows (original + train-only flipped copies)
│   ├── test_v2.csv                 # [v2] 172 unaugmented test rows (149 unseen users)
│   ├── ood_eval_v2.csv             # [v2] 261 extracted hands from 7 unused HaGRID classes
│   ├── caregesture_full.csv        # [v1 backup] 535 rows (6 classes, raw coords)
│   ├── prepared_gestures_full.csv  # [v1 backup]
│   ├── train.csv / test.csv        # [v1 backup] 428 / 107 random split
│   └── caregesture_test.csv / prepared_gestures.csv  # [v1 legacy]
├── models/
│   ├── caregesture_v2_best.pkl     # [Active v2] Calibrated RBF-SVM pipeline bundle (368 KB)
│   ├── caregesture_v2_ood.pkl      # [Active v2] geom38_class_knn_cosine OOD detector (424 KB)
│   ├── caregesture_rf.pkl          # [v1 backup] Baseline Random Forest (5.48 MB)
│   └── caregesture_best.pkl        # [v1 backup] Tuned Random Forest (10.70 MB)
├── reports/
│   ├── extraction_v2_summary.txt
│   ├── dataset_v2_summary.txt
│   ├── model_v2_comparison.csv
│   ├── model_v2_config.json
│   ├── evaluation_v2_report.txt
│   ├── confusion_matrix_v2_fine.png
│   ├── confusion_matrix_v2_meaning.png
│   ├── ood_detector_v2_comparison.csv
│   ├── ood_detector_v2_report.txt
│   ├── ood_detector_v2_tradeoff.png
│   └── ood_rejection_v2.png
├── screenshots/                    # Add presentation screenshots here (currently empty)
├── src/
│   ├── feature_utils.py            # [Active v2] Shared mappings, normalization & 38 geom features
│   ├── extract_landmarks_v2.py     # [Active v2] Bbox-cropped MediaPipe extraction
│   ├── prepare_dataset_v2.py       # [Active v2] Subject-separated split & train-only flip aug
│   ├── train_and_evaluate_v2.py    # [Active v2] 4-model CV, tuning, ablation & OOD eval
│   ├── build_ood_detector_v2.py    # [Active v2] 9-method OOD benchmark & OOF calibration
│   ├── live_prediction_v2.py       # [Active v2] Live webcam detector + OOD + SQLite logger
│   ├── request_db.py               # [Active v2] SQLite persistence & heartbeat helpers
│   ├── dashboard.py                # [Active v2] Dark-theme Streamlit caregiver console
│   ├── extract_landmarks.py        # [v1 backup]
│   ├── prepare_dataset.py          # [v1 backup]
│   ├── split_dataset.py            # [v1 backup]
│   ├── train_models.py             # [v1 backup]
│   ├── evaluate_model.py           # [v1 backup]
│   ├── tune_model.py               # [v1 backup]
│   ├── evaluate_tuned_model.py     # [v1 backup]
│   ├── inspect_model.py            # [v1 backup]
│   ├── live_prediction.py          # [v1 backup]
│   ├── webcam_test.py              # Standalone hand-tracking test
│   └── landmark_test.py            # Standalone 63-feature order diagnostic
├── hand_landmarker.task            # Pre-trained MediaPipe model asset
├── requirements.txt                # Pinned Python package snapshot
├── .gitignore                      # Excludes .venv, dataset/, runtime DB, heartbeat, v1 models & secrets
└── README.md                       # This file
```

---

## 6. Machine Learning Pipeline

### 6.1 HaGRID Dataset & Bbox-Cropped Extraction (`src/extract_landmarks_v2.py`)
- Source: 9 folders from the existing local HaGRID subset (100 `.jpg` images per folder = **900 images**).
- Key data issues solved vs. v1:
  - Many HaGRID images are full-body photos where the hand is very small (causing misses).
  - **211 extracted images** contained multiple hands in the frame; running MediaPipe on the full image risked capturing the resting hand instead of the labeled gesture.
- Solution: Crop each image around the ground-truth `bbox` matching the target label in `dataset/annotations.json` with **35% padding** (retrying at **60% padding** if detection fails), detect up to 2 hands in the crop, and select only the hand whose centroid is closest to the target bbox center.
- **Extraction summary** (`reports/extraction_v2_summary.txt`):
  - **861 / 900 (95.7%)** extracted (**96.6%** of the 891 annotated images; 0 NaNs).
  - Crop strategy: `crop_35` = **834**, `crop_60` = **27**.
  - Handedness: Right = **455**, Left = **406**.
  - Unique `user_id`s: **745**.
  - Failures/skips: **30** `no_hand_in_target_bbox` (`fist`: 11, `like`: 5, `dislike`: 4, `three`: 4, `call`: 3, `no_gesture`: 2, `stop`: 1) and **9** `missing_annotation` (`no_gesture` `-checkpoint.jpg` files absent from `annotations.json`).

### 6.2 Wrist-Relative & Scale-Invariant Normalization (`src/feature_utils.py`)
1. Convert MediaPipe coordinates to isotropic pixel-proportional space (`x * width`, `y * height`, `z * width`).
2. Subtract wrist landmark `p0` so `p0 = (0, 0, 0)` (verified max `|err| = 0.00e+00`).
3. Divide `(dx, dy, dz)` by the maximum 2D radial distance from the wrist (`max_i sqrt(dx_i^2 + dy_i^2)`), keeping monocular `z` noise from distorting scale (verified 2D max radius = `1.000000` for every hand).
4. **Preserve orientation** (no rotation normalization) so `like` vs. `dislike` and `palm`/`stop` orientations remain distinguishable.

### 6.3 Feature Engineering (101 Features)
- **63 normalized coordinates** (`nx0..nx20, ny0..ny20, nz0..nz20`, grouped by axis).
- **38 geometric features:**
  - 15 joint flexion angles (3 joints × 5 fingers)
  - 5 fingertip-to-wrist distances
  - 4 thumb-tip pinch distances (`d_4_8`, `d_4_12`, `d_4_16`, `d_4_20`)
  - 4 adjacent finger spread distances (`d_8_12`, `d_12_16`, `d_16_20`, `d_4_5`)
  - 3 palm normal vector components (`cross(p5 - p0, p17 - p0)`)
  - 2 thumb vertical direction values (`thumb_dy_wrist`, `thumb_dy_mcp`)
  - 5 finger extension ratios (`d(tip, wrist) / d(pip_or_mcp, wrist)`)

### 6.4 Subject-Separated Split & Train-Only Augmentation (`src/prepare_dataset_v2.py`)
- Split: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by **`user_id`**.
  - `train_v2.csv`: **689** original rows (**596** unique users)
  - `train_v2_aug.csv`: **1,378** rows (original + horizontally mirrored copies with recomputed geometry and swapped `Left`/`Right`)
  - `test_v2.csv`: **172** unaugmented rows (**149** unseen users)
- Leakage verification (`reports/dataset_v2_summary.txt`): **0** `user_id` overlap, **0** filename overlap, **0** augmented rows in `test_v2.csv`.
- Inside `train_and_evaluate_v2.py` CV, horizontal-flip augmentation is applied **strictly inside each training fold**; validation folds always hold real, unaugmented images from unseen subjects.

### 6.5 Classifier Selection (`src/train_and_evaluate_v2.py`)
- Compared **RBF-SVM**, **Random Forest**, **Extra Trees**, and **MLP** across `raw_63`, `norm_63`, and `norm_plus_geom_101`.
- Winner selected strictly by **subject-separated 5-fold CV macro-F1**: **RBF-SVM** wrapped in `StandardScaler` + `CalibratedClassifierCV(method="sigmoid", cv=5, ensemble=False)`.
- Best hyperparameters (`reports/model_v2_config.json`): `C = 10.0`, `gamma = 0.005`, `class_weight = "balanced"`.

### 6.6 Distance-Based OOD Detection (`src/build_ood_detector_v2.py`)
- Benchmarked 9 distance-based methods (k-NN Euclidean/Cosine, global k-NN, Ledoit-Wolf Mahalanobis, shared Mahalanobis, PCA Mahalanobis, 38D geometric Mahalanobis, 38D geometric k-NN cosine, and 38D max-z).
- Winner: **`geom38_class_knn_cosine`** (`k = 5`, standardized 38D geometric slice) with **per-class thresholds calibrated strictly from out-of-fold validation percentiles** on `train_v2.csv` (default **`P95`**).
- Operating on the 38D geometric slice prevented single-finger mismatches (such as `four` vs. `three`) from being diluted across 63 coordinates.

---

## 7. Actual Evaluation Results

All figures below are copied directly from `reports/evaluation_v2_report.txt`, `reports/model_v2_comparison.csv`, and `reports/ood_detector_v2_report.txt`.

### 7.1 Feature-Set Ablation (Mean Across 4 Baseline Models)

| Feature Set | Features | Mean CV Macro-F1 | Mean Test Fine Acc | Mean Test Meaning Acc |
|---|---:|---:|---:|---:|
| `raw_63` | 63 | 0.8136 | 0.8270 | 0.8532 |
| `norm_63` | 63 | 0.9449 | 0.9433 | 0.9593 |
| **`norm_plus_geom_101`** | **101** | **0.9755** | **0.9694** | **0.9811** |

### 7.2 Tuned Model Comparison on `norm_plus_geom_101`

| Model | CV Fine Macro-F1 | Test Fine Acc | Test Fine F1 | Test Meaning Acc | Test Meaning F1 | Neutral FPR @60% |
|---|---:|---:|---:|---:|---:|---:|
| **RBF-SVM** *(winner)* | **0.9793 ± 0.0138** | **0.9767** | **0.9767** | **0.9826** | **0.9789** | **0.0000** |
| Extra Trees | 0.9792 ± 0.0121 | 0.9767 | 0.9767 | 0.9826 | 0.9789 | 0.0000 |
| Random Forest | 0.9790 ± 0.0102 | 0.9767 | 0.9767 | 0.9826 | 0.9789 | 0.0000 |
| MLP | 0.9765 ± 0.0116 | 0.9477 | 0.9484 | 0.9767 | 0.9694 | 0.0556 |

- **Flip-augmentation ablation (winner params):** Without flip aug: CV F1 `0.9778`, Test Fine `0.9651`, Test Meaning `0.9767` → With flip aug: CV F1 **`0.9793`**, Test Fine **`0.9767`**, Test Meaning **`0.9826`**.
- **Winner CV (unaugmented val folds):** Acc **`0.9796 ± 0.0134`**, Balanced Acc **`0.9793`**, Macro-F1 **`0.9793 ± 0.0138`**.
- **v1 backup baselines** *(note: different 6-class random split, not strictly identical benchmark)*:
  - `caregesture_rf.pkl`: acc `0.6729`, balanced acc `0.6745`, macro-F1 `0.6761`.
  - `caregesture_best.pkl`: acc `0.6636`, balanced acc `0.6662`, macro-F1 `0.6663`.

### 7.3 Held-Out Test Set Reports (`test_v2.csv`, 172 images, 149 unseen users)

- **Fine-grained:** Accuracy **0.9767**, Balanced Acc **0.9765**, Macro-F1 **0.9767**
- **Mapped meanings:** Accuracy **0.9826**, Balanced Acc **0.9769**, Macro-F1 **0.9789**
- **Neutral FPR:** **0.0000** (raw and at `>= 60%` confidence)

| Fine-Grained Class | Precision | Recall | F1 | Support | Mapped Request | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `palm` | 0.95 | 1.00 | 0.98 | 20 | `help` | 0.98 | 1.00 | 0.99 | 40 |
| `stop` | 0.95 | 0.95 | 0.95 | 20 | `call_caregiver` | 1.00 | 0.95 | 0.97 | 20 |
| `call` | 1.00 | 0.95 | 0.97 | 20 | `comfort` | 0.95 | 1.00 | 0.97 | 19 |
| `like` | 0.95 | 1.00 | 0.97 | 19 | `discomfort` | 1.00 | 0.95 | 0.97 | 19 |
| `dislike` | 1.00 | 0.95 | 0.97 | 19 | `food` | 1.00 | 0.94 | 0.97 | 17 |
| `fist` | 1.00 | 0.94 | 0.97 | 17 | `water` | 1.00 | 1.00 | 1.00 | 39 |
| `three` | 1.00 | 1.00 | 1.00 | 19 | `neutral` | 0.95 | 1.00 | 0.97 | 18 |
| `three2` | 1.00 | 1.00 | 1.00 | 20 | | | | | |
| `no_gesture` | 0.95 | 1.00 | 0.97 | 18 | | | | | |

### 7.4 OOD Rejection Results (`geom38_class_knn_cosine`, `n = 261` unused HaGRID hands)

- **Confidence-only baseline (`>= 60%`, no OOD detector):** AUROC `0.6448`, Active ID kept `98.1%`, OOD rejected **`37.2%`** (false alerts **`62.8%`**).
- **`geom38_class_knn_cosine` (per-class OOF `P95`):** AUROC (all) **`0.9677`**, AUROC (hard OOD) **`0.9912`**, Active ID kept **`96.8%`**, Neutral FPR **`0.0%`**, OOD rejected **`96.2%`** (false alerts **`3.8%`**).

**Per-class OOF `P95` thresholds:** `call`: `0.2700` | `dislike`: `0.3021` | `fist`: `0.2248` | `like`: `0.2071` | `no_gesture`: `0.4115` | `palm`: `0.0535` | `stop`: `0.0586` | `three`: `0.1274` | `three2`: `0.1039`.

**Trade-off across OOF percentiles:**
- `P95` *(default)*: ID kept **96.8%**, Neutral FPR **0.0%**, OOD rejected **96.2%** (`four`: **73.0%**)
- `P97`: ID kept **96.8%**, Neutral FPR **0.0%**, OOD rejected **86.6%** (`four`: **5.4%**)
- `P99`: ID kept **98.0%**, Neutral FPR **0.0%**, OOD rejected **85.8%** (`four`: **0.0%**)

**Per-class OOD rejection at `P95`:**

| Unused HaGRID Class | Samples | Rejected % | Neutral | Low-Conf | OOD Gate | False Alerts |
|---|---:|---:|---:|---:|---:|---|
| `one` | 40 | **100.0%** | 1 | 21 | 18 | 0 |
| `peace` | 36 | **100.0%** | 0 | 0 | 36 | 0 |
| `ok` | 40 | **100.0%** | 1 | 0 | 39 | 0 |
| `rock` | 39 | **100.0%** | 2 | 6 | 31 | 0 |
| `point` | 30 | **100.0%** | 30 | 0 | 0 | 0 |
| `mute` | 39 | **100.0%** | 36 | 0 | 3 | 0 |
| `four` | 37 | **73.0%** | 0 | 0 | 27 | 10 (`water`) |

**Per-meaning ID test retention at `P95`:** `help` 38/40 (95.0%), `call_caregiver` 19/20 (95.0%), `comfort` 19/19 (100.0%), `discomfort` 18/19 (94.7%), `food` 16/17 (94.1%), `water` 39/39 (100.0%), `neutral` 18/18 (100.0% safely non-alerting).

**Generated plots:**
- `reports/confusion_matrix_v2_fine.png`
- `reports/confusion_matrix_v2_meaning.png`
- `reports/ood_rejection_v2.png`
- `reports/ood_detector_v2_tradeoff.png`

---

## 8. SQLite Database & Request Lifecycle

Database path: `data/caregesture_requests.db` (SQLite with `WAL` mode enabled once on `init_db()` and `busy_timeout=5000`).

### Table: `patient_requests`

| Column | Type | Description |
|---|---|---|
| `id` | `INTEGER PRIMARY KEY AUTOINCREMENT` | Unique request identifier |
| `request_type` | `TEXT NOT NULL` | `Help`, `Call caregiver`, `Comfort`, `Discomfort`, `Food`, `Water` |
| `status` | `TEXT NOT NULL DEFAULT 'Pending'` | `Pending`, `Acknowledged`, or `Completed` |
| `source` | `TEXT NOT NULL DEFAULT 'manual'` | `webcam` or `manual` |
| `confidence` | `REAL` | Aggregated model confidence (0–100%) for webcam requests |
| `sub_pose` | `TEXT` | Winning fine-grained HaGRID class (`palm`, `stop`, `three`, etc.) |
| `created_at` | `TEXT NOT NULL` | Local creation timestamp (`YYYY-MM-DD HH:MM:SS`) |
| `acknowledged_at` | `TEXT` | Set when caregiver clicks **Acknowledge** |
| `completed_at` | `TEXT` | Set when caregiver clicks **Complete** |

### Lifecycle
```mermaid
stateDiagram-v2
    [*] --> Pending: Confirmed webcam gesture\nor manual test button
    Pending --> Acknowledged: Caregiver clicks Acknowledge
    Pending --> Completed: Caregiver clicks Complete
    Acknowledged --> Completed: Caregiver clicks Complete
    Completed --> [*]: Stored in Request History\n(exportable as CSV)
```

---

## 9. Installation Instructions

Run in Windows PowerShell from `C:\Users\hp\CareGesture`:

```powershell
# 1. Create virtual environment (if not already present)
python -m venv .venv

# 2. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
```

Ensure `hand_landmarker.task` is located in the project root (`C:\Users\hp\CareGesture\hand_landmarker.task`).

*(Optional — only needed if reproducing Stage 1/2 from scratch; pre-trained v2 models are already saved in `models/`):*
```powershell
.\.venv\Scripts\python.exe src\extract_landmarks_v2.py
.\.venv\Scripts\python.exe src\prepare_dataset_v2.py
.\.venv\Scripts\python.exe src\train_and_evaluate_v2.py
.\.venv\Scripts\python.exe src\build_ood_detector_v2.py
```

---

## 10. Running CareGesture (Laptop & Mobile)

Open **two PowerShell terminals** in `C:\Users\hp\CareGesture`.

### Terminal 1 — Start the Caregiver Dashboard
```powershell
cd C:\Users\hp\CareGesture
.\.venv\Scripts\streamlit.exe run src\dashboard.py --server.address 0.0.0.0 --server.port 8501
```
- **Laptop browser:** `http://localhost:8501`

### Terminal 2 — Start Live Webcam Gesture Detection
```powershell
cd C:\Users\hp\CareGesture
.\.venv\Scripts\python.exe src\live_prediction_v2.py
```
- Press `c` to reset session stats, `q` (or `Ctrl+C`) to exit cleanly.
- To test the dashboard without a webcam, expand **Manual Testing Panel** on **Overview** and click any request button or **Generate Demo Batch (4 requests)**.

### Connecting a Mobile Device (Same Wi-Fi Network)
1. Ensure both the **laptop** and **mobile phone** are connected to the same Wi-Fi network (or mobile hotspot).
2. On the laptop, find your local IPv4 address:
   ```powershell
   ipconfig
   ```
   Look for **IPv4 Address** under your active Wi-Fi adapter (e.g., `192.168.x.x`).
3. On your mobile browser, open:
   ```text
   http://<laptop-IPv4-address>:8501
   ```
4. If the page does not load on mobile, allow **TCP port 8501** on Private networks in Windows Defender Firewall.

---

## 11. Known Limitations

- **Not for clinical use:** Trained on public HaGRID webcam photos (mostly standing, upright, well-lit indoor scenes). Not evaluated on real bedside patients, reclined postures, low lighting, tremors, or partially occluded hands.
- **Single-split test size:** `test_v2.csv` has 172 images (17–20 per fine-grained class), so 1 misclassified image shifts class recall by ~5%.
- **Residual `four` OOD leakage:** At default `P95`, `geom38_class_knn_cosine` rejects `100%` of `one`, `peace`, `ok`, `rock`, `point`, and `mute`, but `10/37 (27%)` of `four` images still pass through as `water`.
- **Single-hand tracking:** Live inference tracks `num_hands=1` at a time.
- **Mobile browser notification limits:** Over local HTTP, Web Push / lock-screen background alerts are unavailable (requires HTTPS + Service Workers). Notifications work while the mobile browser tab is open, and mobile browsers block audio chime autoplay until the user taps the page once.
- **No authentication or encryption:** Intended strictly for a trusted local Wi-Fi academic demonstration.
- **Class imbalance at mapped meaning level:** `help` (`palm`+`stop`) and `water` (`three`+`three2`) have ~2× the training samples of single-folder meanings (handled during training by using balanced fine-grained classes and `class_weight="balanced"`).

---

## 12. Future Work

- Collect IRB-approved real bedside patient/caregiver data covering reclined angles, dim lighting, and limited hand dexterity.
- Add `four` and additional active unused HaGRID classes as negative/reject examples to close the remaining `four → water` gap.
- Add HTTPS + PWA/Service Worker support for true mobile push notifications and role-based caregiver login.
- Support multi-patient rooms (patient ID / bed number) and configurable custom gesture-to-request profiles.
- Add automated unit/CI tests for the feature extraction, OOD detector, and SQLite helpers.

---

## 13. Missing Information to Add Before Submission

The following items are not stored in the project files and should be added to your final college report/slides:
- **Student name(s), roll/ID number(s), department, semester, college name, and project guide name.**
- **Exact HaGRID dataset version/citation URL** used when downloading the 34-class subset.
- **Measured live performance on your demo hardware** (average webcam FPS, end-to-end gesture-to-mobile latency, and lighting/distance notes).
- **Presentation screenshots** (the `screenshots/` directory is currently empty).
