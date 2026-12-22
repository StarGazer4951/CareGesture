"""Live webcam inference and real-time stats overlay for CareGesture v2.

Loads:
- Frozen classifier bundle: `models/caregesture_v2_best.pkl` (never modified)
- Standalone OOD detector:  `models/caregesture_v2_ood.pkl`

Uses the shared normalization and geometric features in `feature_utils.py`,
aggregates fine-grained HaGRID probabilities into CareGesture meanings, applies
distance-based unknown-gesture rejection, and displays live stats (FPS,
detection rate, OOD ratio, top-3 probability bars, hold timer, vote counts,
and top sub-pose).

Displays:
- `NO GESTURE` for neutral / resting hands
- `UNCERTAIN`  for low-confidence (<60%) or OOD-rejected poses
- `Detecting: <request>` while stabilizing (<0.5s)
- `<request>` when confirmed (>=0.5s)

Preserves `src/live_prediction.py` (v1) untouched as a backup.
"""

from __future__ import annotations

from collections import Counter, deque
import math
from pathlib import Path
import time

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd

from feature_utils import (
    extract_feature_dict,
    map_probabilities_to_meanings,
)
from request_db import MEANING_TO_DISPLAY, create_request, init_db, write_webcam_heartbeat

# Paths resolved from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_BUNDLE_PATH = PROJECT_ROOT / "models" / "caregesture_v2_best.pkl"
OOD_DETECTOR_PATH = PROJECT_ROOT / "models" / "caregesture_v2_ood.pkl"
LANDMARKER_PATH = PROJECT_ROOT / "hand_landmarker.task"

# Prediction stability & OOD rejection settings
WINDOW_SIZE = 10
CONFIDENCE_THRESHOLD = 0.60  # 60% minimum aggregated confidence
STABILITY_DURATION = 0.5     # seconds required to confirm a gesture
USE_OOD_DETECTOR = True
OOD_PERCENTILE = 95          # calibrated OOF percentile: 90, 95, 97, 98, or 99
SEND_TO_DASHBOARD = True     # log confirmed gestures to SQLite for dashboard
REQUEST_COOLDOWN_SECONDS = 8.0  # per-gesture cooldown to prevent duplicates

# Hand skeleton connections for visual tracking overlay
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def compute_ood_score(ood_dict: dict, x_row: np.ndarray, pred_class: str) -> float:
    """Compute distance-based OOD score for one sample using saved detector dict."""
    method = ood_dict["method"]
    feat_idx = ood_dict["feat_indices"]
    xs = x_row[:, feat_idx]

    if method == "geom38_class_max_z":
        z = np.abs(xs[0] - ood_dict["class_means"][pred_class]) / ood_dict["class_stds"][pred_class]
        return float(np.mean(np.sort(z)[-3:]))

    z = ood_dict["scaler"].transform(xs)
    if method == "class_mahalanobis_pca" and ood_dict.get("pca") is not None:
        z = ood_dict["pca"].transform(z)

    if method == "global_knn":
        dists, _ = ood_dict["global_nn"].kneighbors(z)
        return float(dists.mean())

    if method in ("class_knn", "class_knn_cosine", "geom38_class_knn_cosine"):
        dists, _ = ood_dict["class_nn"][pred_class].kneighbors(z)
        return float(dists.mean())

    if method in ("class_mahalanobis_lw", "class_mahalanobis_pca", "geom38_mahalanobis_lw"):
        diff = z[0] - ood_dict["class_means"][pred_class]
        d2 = float(diff @ ood_dict["class_prec"][pred_class] @ diff)
        return math.sqrt(max(0.0, d2))

    if method == "class_mahalanobis_shared":
        diff = z[0] - ood_dict["class_means"][pred_class]
        d2 = float(diff @ ood_dict["shared_prec"] @ diff)
        return math.sqrt(max(0.0, d2))

    raise ValueError(f"Unsupported OOD method: {method}")


def get_ood_threshold(ood_dict: dict, pred_class: str, percentile: int) -> float:
    """Look up calibrated per-class OOD threshold for the selected percentile."""
    per_cls = ood_dict.get("oof_stats", {}).get("per_class_percentiles", {})
    pct_key = str(percentile)
    if pred_class in per_cls and pct_key in per_cls[pred_class]:
        return float(per_cls[pred_class][pct_key])
    return float(ood_dict["class_thresholds"].get(pred_class, ood_dict["threshold"]))


def draw_landmarks_mirrored(frame, hand_landmarks, width: int, height: int) -> None:
    pts = []
    for lm in hand_landmarks:
        x = max(0, min(width - 1, width - 1 - int(lm.x * width)))
        y = max(0, min(height - 1, int(lm.y * height)))
        pts.append((x, y))

    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, pts[start_idx], pts[end_idx], (255, 180, 0), 2)

    for x, y in pts:
        cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)


def draw_prob_bars(frame, top_items: list[tuple[str, float]], x: int, y_start: int) -> None:
    bar_w = 180
    bar_h = 16
    gap = 26

    for idx, (label, prob) in enumerate(top_items):
        y = y_start + idx * gap
        fill_w = int(bar_w * max(0.0, min(1.0, prob)))
        color = (0, 200, 0) if prob >= CONFIDENCE_THRESHOLD else (0, 165, 255)
        if label == "neutral":
            color = (180, 180, 180)

        cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (60, 60, 60), -1)
        cv2.rectangle(frame, (x, y), (x + fill_w, y + bar_h), color, -1)
        cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (220, 220, 220), 1)
        cv2.putText(
            frame,
            f"{label}: {prob * 100:.1f}%",
            (x + bar_w + 10, y + 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )


def main() -> None:
    if not MODEL_BUNDLE_PATH.exists():
        raise FileNotFoundError(
            f"Missing v2 model bundle: {MODEL_BUNDLE_PATH}\n"
            "Run src/train_and_evaluate_v2.py first."
        )
    if not LANDMARKER_PATH.exists():
        raise FileNotFoundError(f"Missing MediaPipe model: {LANDMARKER_PATH}")

    bundle = joblib.load(MODEL_BUNDLE_PATH)
    pipeline = bundle["pipeline"]
    feature_columns: list[str] = bundle["feature_columns"]
    include_geometry: bool = bool(bundle["include_geometry"])
    classes: list[str] = list(bundle["classes"])
    model_name: str = bundle.get("model_name", "v2")
    feat_set: str = bundle.get("feature_set", "v2")

    ood_dict = None
    if USE_OOD_DETECTOR:
        if not OOD_DETECTOR_PATH.exists():
            raise FileNotFoundError(
                f"Missing OOD detector: {OOD_DETECTOR_PATH}\n"
                "Run src/build_ood_detector_v2.py first."
            )
        ood_dict = joblib.load(OOD_DETECTOR_PATH)
        print(
            f"Loaded OOD detector: {ood_dict['method']} "
            f"(calibrated per-class OOF P{OOD_PERCENTILE})"
        )

    print(f"Loaded CareGesture v2 model: {model_name} ({feat_set}, {len(feature_columns)} features)")
    if SEND_TO_DASHBOARD:
        try:
            init_db()
            write_webcam_heartbeat("online", fps=0.0, hand_detected=False, last_label="starting")
            print(f"Dashboard SQLite logging: ON (cooldown={REQUEST_COOLDOWN_SECONDS:.0f}s)")
        except Exception as db_exc:
            print(f"[DB] Startup warning (will retry on gesture confirmation): {db_exc}")
    print("Controls: [c] reset session stats | [q] quit")

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(LANDMARKER_PATH)),
        running_mode=RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    last_timestamp = -1
    prev_fps_time = time.monotonic()
    fps_window = deque(maxlen=30)

    # Rolling window entries: (frame_label, raw_conf, top_subpose, ood_ratio, reject_reason)
    prediction_window: deque[tuple[str, float, str, float, str]] = deque(maxlen=WINDOW_SIZE)
    candidate_meaning: str | None = None
    candidate_start_time: float | None = None
    confirmed_meaning: str | None = None

    # Session stats
    total_frames = 0
    detected_frames = 0
    state_counts: Counter[str] = Counter()
    reject_reason_counts: Counter[str] = Counter()
    confirmed_counts: Counter[str] = Counter()
    last_confirmed_event: str | None = None
    last_heartbeat_time = 0.0
    consecutive_read_failures = 0
    MAX_READ_FAILURES = 10

    try:
        with HandLandmarker.create_from_options(options) as landmarker:
            while cap.isOpened():
                success, frame = cap.read()
                if not success:
                    consecutive_read_failures += 1
                    if consecutive_read_failures >= MAX_READ_FAILURES:
                        print("[CAM] Camera stream lost after repeated read failures.")
                        break
                    time.sleep(0.2)
                    continue
                consecutive_read_failures = 0

                total_frames += 1
                img_h, img_w = frame.shape[:2]

                # Detect on unflipped frame to match unflipped HaGRID training images
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                timestamp = int(cv2.getTickCount() / cv2.getTickFrequency() * 1000)
                if timestamp <= last_timestamp:
                    timestamp = last_timestamp + 1
                last_timestamp = timestamp

                result = landmarker.detect_for_video(mp_image, timestamp)

                # Mirror ONLY for display so overlay text reads normally
                display_frame = cv2.flip(frame, 1)

                header_text = "NO GESTURE (No hand)"
                sub_text = ""
                text_color = (200, 200, 200)
                top_three: list[tuple[str, float]] = []

                if result.hand_landmarks:
                    detected_frames += 1
                    hand = result.hand_landmarks[0]
                    draw_landmarks_mirrored(display_frame, hand, img_w, img_h)

                    try:
                        feat_dict = extract_feature_dict(
                            hand,
                            img_w,
                            img_h,
                            include_geometry=include_geometry,
                        )
                        x_list = [feat_dict[col] for col in feature_columns]
                        features_df = pd.DataFrame([x_list], columns=feature_columns)
                        x_row = np.asarray([x_list], dtype=np.float64)

                        proba = pipeline.predict_proba(features_df)[0]
                        top_raw_idx = int(np.argmax(proba))
                        top_raw_label = classes[top_raw_idx]

                        meaning_probs, raw_meaning, raw_conf = map_probabilities_to_meanings(
                            classes, proba
                        )
                        top_three = sorted(
                            meaning_probs.items(),
                            key=lambda kv: kv[1],
                            reverse=True,
                        )[:3]

                        # Compute distance-based OOD ratio (>1.0 = out of distribution)
                        ood_ratio = 0.0
                        is_ood = False
                        if ood_dict is not None and raw_meaning != "neutral":
                            ood_score = compute_ood_score(ood_dict, x_row, top_raw_label)
                            ood_thresh = get_ood_threshold(ood_dict, top_raw_label, OOD_PERCENTILE)
                            ood_ratio = ood_score / max(ood_thresh, 1e-8)
                            is_ood = ood_ratio > 1.0

                        if raw_meaning == "neutral":
                            frame_label = "NO GESTURE"
                            reject_reason = "neutral"
                        elif is_ood:
                            frame_label = "UNCERTAIN"
                            reject_reason = "ood"
                        elif raw_conf < CONFIDENCE_THRESHOLD:
                            frame_label = "UNCERTAIN"
                            reject_reason = "low_conf"
                        else:
                            frame_label = raw_meaning
                            reject_reason = "accepted"

                        prediction_window.append(
                            (frame_label, raw_conf, top_raw_label, ood_ratio, reject_reason)
                        )

                        vote_counts = Counter(lbl for lbl, _, _, _, _ in prediction_window)
                        voted_label, vote_count = vote_counts.most_common(1)[0]

                        matching = [item for item in prediction_window if item[0] == voted_label]
                        avg_conf = sum(item[1] for item in matching) / len(matching)
                        avg_ood_ratio = sum(item[3] for item in matching) / len(matching)
                        top_subpose = Counter(item[2] for item in matching).most_common(1)[0][0]
                        top_reason = Counter(item[4] for item in matching).most_common(1)[0][0]

                        now = time.monotonic()

                        if voted_label == "UNCERTAIN":
                            candidate_meaning = None
                            candidate_start_time = None
                            confirmed_meaning = None
                            last_confirmed_event = None
                            header_text = f"UNCERTAIN ({avg_conf * 100:.1f}%)"
                            reason_tag = "OOD" if top_reason == "ood" else "LowConf"
                            sub_text = (
                                f"Rejected: {reason_tag} | OOD: {avg_ood_ratio:.2f}x | "
                                f"Sub: {top_subpose} | Votes: {vote_count}/{len(prediction_window)}"
                            )
                            text_color = (0, 165, 255)
                            state_counts["UNCERTAIN"] += 1
                            reject_reason_counts[top_reason] += 1
                        elif voted_label == "NO GESTURE":
                            candidate_meaning = None
                            candidate_start_time = None
                            confirmed_meaning = None
                            last_confirmed_event = None
                            header_text = f"NO GESTURE ({avg_conf * 100:.1f}%)"
                            sub_text = f"Idle / Neutral | Votes: {vote_count}/{len(prediction_window)}"
                            text_color = (220, 220, 220)
                            state_counts["NO GESTURE"] += 1
                        else:
                            if voted_label != candidate_meaning:
                                candidate_meaning = voted_label
                                candidate_start_time = now
                                confirmed_meaning = None
                                last_confirmed_event = None

                            elapsed = now - candidate_start_time
                            ood_str = f"OOD: {avg_ood_ratio:.2f}x" if ood_dict is not None else "OOD: off"
                            if elapsed >= STABILITY_DURATION:
                                confirmed_meaning = voted_label
                                header_text = f"{confirmed_meaning} ({avg_conf * 100:.1f}%)"
                                sub_text = (
                                    f"CONFIRMED | {ood_str} | Sub: {top_subpose} | "
                                    f"Votes: {vote_count}/{len(prediction_window)}"
                                )
                                text_color = (0, 255, 0)
                                state_counts["confirmed"] += 1
                                if last_confirmed_event != confirmed_meaning:
                                    confirmed_counts[confirmed_meaning] += 1
                                    last_confirmed_event = confirmed_meaning
                                    if SEND_TO_DASHBOARD and confirmed_meaning in MEANING_TO_DISPLAY:
                                        display_type = MEANING_TO_DISPLAY[confirmed_meaning]
                                        try:
                                            req_id = create_request(
                                                request_type=display_type,
                                                source="webcam",
                                                confidence=round(avg_conf * 100.0, 1),
                                                sub_pose=top_subpose,
                                                cooldown_seconds=REQUEST_COOLDOWN_SECONDS,
                                            )
                                            if req_id is not None:
                                                print(f"[DB] Logged #{req_id}: {display_type} ({avg_conf*100:.1f}%, {top_subpose})")
                                        except Exception as db_exc:
                                            print(f"[DB] Failed to log request: {db_exc}")
                            else:
                                header_text = f"Detecting: {voted_label} ({avg_conf * 100:.1f}%)"
                                sub_text = (
                                    f"Hold: {elapsed:.2f}s / {STABILITY_DURATION:.1f}s | {ood_str} | "
                                    f"Sub: {top_subpose} | Votes: {vote_count}/{len(prediction_window)}"
                                )
                                text_color = (0, 255, 255)
                                state_counts["detecting"] += 1
                    except ValueError:
                        header_text = "UNCERTAIN (Invalid landmarks)"
                        text_color = (0, 165, 255)
                else:
                    prediction_window.clear()
                    candidate_meaning = None
                    candidate_start_time = None
                    confirmed_meaning = None
                    last_confirmed_event = None
                    state_counts["no_hand"] += 1

                # FPS tracking
                now_fps = time.monotonic()
                dt = now_fps - prev_fps_time
                prev_fps_time = now_fps
                if dt > 0:
                    fps_window.append(1.0 / dt)
                avg_fps = sum(fps_window) / len(fps_window) if fps_window else 0.0
                det_rate = (detected_frames / total_frames * 100.0) if total_frames else 0.0

                # Write lightweight heartbeat every ~2s so dashboard shows Online/Offline
                if SEND_TO_DASHBOARD and (now_fps - last_heartbeat_time >= 2.0):
                    write_webcam_heartbeat(
                        "online",
                        fps=avg_fps,
                        hand_detected=bool(result.hand_landmarks),
                        last_label=header_text,
                    )
                    last_heartbeat_time = now_fps

                # Top stats banner
                overlay = display_frame.copy()
                cv2.rectangle(overlay, (0, 0), (img_w, 102), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.55, display_frame, 0.45, 0, display_frame)

                cv2.putText(
                    display_frame, header_text, (20, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, text_color, 2,
                )
                if sub_text:
                    cv2.putText(
                        display_frame, sub_text, (20, 72),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.53, text_color, 1,
                    )
                ood_tag = f"OOD:P{OOD_PERCENTILE}" if ood_dict is not None else "OOD:OFF"
                db_tag = "DB:ON" if SEND_TO_DASHBOARD else "DB:OFF"
                cv2.putText(
                    display_frame,
                    f"{model_name} | {ood_tag} | {db_tag} | FPS: {avg_fps:.1f} | Hand Det: {det_rate:.1f}% ({detected_frames}/{total_frames})",
                    (20, 94),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.47, (200, 220, 255), 1,
                )

                # Bottom-left top-3 probability bars
                if top_three:
                    bar_bg = display_frame.copy()
                    cv2.rectangle(bar_bg, (10, img_h - 105), (345, img_h - 10), (0, 0, 0), -1)
                    cv2.addWeighted(bar_bg, 0.55, display_frame, 0.45, 0, display_frame)
                    draw_prob_bars(display_frame, top_three, x=20, y_start=img_h - 92)

                cv2.putText(
                    display_frame, "[c] reset  [q] quit", (img_w - 165, img_h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1,
                )

                cv2.imshow("CareGesture v2 Live Stats", display_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("c"):
                    prediction_window.clear()
                    candidate_meaning = None
                    candidate_start_time = None
                    confirmed_meaning = None
                    last_confirmed_event = None
                    total_frames = 0
                    detected_frames = 0
                    state_counts.clear()
                    reject_reason_counts.clear()
                    confirmed_counts.clear()
                    print("Session stats reset.")
    except KeyboardInterrupt:
        print("\nStopping webcam detector (KeyboardInterrupt)...")
    finally:
        if SEND_TO_DASHBOARD:
            write_webcam_heartbeat("stopped", fps=0.0, hand_detected=False, last_label="stopped")
        cap.release()
        cv2.destroyAllWindows()

    print("\n=== CAREGESTURE V2 WEBCAM SESSION STATS ===")
    print(f"Total frames:     {total_frames}")
    det_pct = (detected_frames / total_frames * 100.0) if total_frames else 0.0
    print(f"Hands detected:   {detected_frames} ({det_pct:.1f}%)")
    if fps_window:
        print(f"Recent avg FPS:   {sum(fps_window) / len(fps_window):.1f}")
    print(f"Frame states:     {dict(state_counts)}")
    print(f"Reject reasons:   {dict(reject_reason_counts)}")
    print(f"Confirmed events: {dict(confirmed_counts)}")


if __name__ == "__main__":
    main()
