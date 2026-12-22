from collections import Counter, deque
import time

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib

# Prediction stability settings
WINDOW_SIZE = 10
CONFIDENCE_THRESHOLD = 0.60  # 60% minimum confidence
STABILITY_DURATION = 0.5     # seconds required to confirm a gesture

# Feature order matching training data (x0-x20, y0-y20, z0-z20)
FEATURE_COLUMNS = (
    [f"x{i}" for i in range(21)]
    + [f"y{i}" for i in range(21)]
    + [f"z{i}" for i in range(21)]
)

# Load trained model
model = joblib.load("models/caregesture_rf.pkl")

# MediaPipe setup
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)

# Start webcam
cap = cv2.VideoCapture(0)
last_timestamp = -1

# Rolling prediction buffer and stability tracking
prediction_window = deque(maxlen=WINDOW_SIZE)
candidate_gesture = None
candidate_start_time = None
confirmed_gesture = None

with HandLandmarker.create_from_options(options) as landmarker:

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            break

        # Detect on the unflipped frame to match unflipped training images
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int(cv2.getTickCount() / cv2.getTickFrequency() * 1000)
        if timestamp <= last_timestamp:
            timestamp = last_timestamp + 1
        last_timestamp = timestamp

        result = landmarker.detect_for_video(
            mp_image,
            timestamp
        )

        prediction_text = "No hand detected"
        status_text = ""
        text_color = (200, 200, 200)

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            x_values = [point.x for point in hand]
            y_values = [point.y for point in hand]
            z_values = [point.z for point in hand]
            features = x_values + y_values + z_values

            features_df = pd.DataFrame([features], columns=FEATURE_COLUMNS)

            probabilities = model.predict_proba(features_df)[0]

            prediction_index = np.argmax(probabilities)
            raw_prediction = model.classes_[prediction_index]
            raw_confidence = float(probabilities[prediction_index])

            # Treat low-confidence frames as "Uncertain" in the rolling window
            if raw_confidence >= CONFIDENCE_THRESHOLD:
                frame_label = raw_prediction
            else:
                frame_label = "Uncertain"

            prediction_window.append((frame_label, raw_confidence))

            # Majority vote over the last WINDOW_SIZE predictions
            vote_counts = Counter(label for label, _ in prediction_window)
            voted_gesture, vote_count = vote_counts.most_common(1)[0]

            matching_confidences = [
                conf for label, conf in prediction_window if label == voted_gesture
            ]
            avg_confidence = sum(matching_confidences) / len(matching_confidences)

            now = time.monotonic()

            if voted_gesture == "Uncertain":
                candidate_gesture = None
                candidate_start_time = None
                confirmed_gesture = None
                prediction_text = f"Uncertain ({avg_confidence * 100:.1f}%)"
                status_text = f"Votes: {vote_count}/{len(prediction_window)} | Min: {CONFIDENCE_THRESHOLD * 100:.0f}%"
                text_color = (0, 165, 255)
            else:
                if voted_gesture != candidate_gesture:
                    candidate_gesture = voted_gesture
                    candidate_start_time = now
                    confirmed_gesture = None

                elapsed = now - candidate_start_time

                if elapsed >= STABILITY_DURATION:
                    confirmed_gesture = voted_gesture
                    prediction_text = f"{confirmed_gesture} ({avg_confidence * 100:.1f}%)"
                    status_text = f"Confirmed | Votes: {vote_count}/{len(prediction_window)}"
                    text_color = (0, 255, 0)
                else:
                    prediction_text = f"Detecting: {voted_gesture} ({avg_confidence * 100:.1f}%)"
                    status_text = f"Hold: {elapsed:.2f}s / {STABILITY_DURATION:.1f}s | Votes: {vote_count}/{len(prediction_window)}"
                    text_color = (0, 255, 255)
        else:
            prediction_window.clear()
            candidate_gesture = None
            candidate_start_time = None
            confirmed_gesture = None

        # Mirror only the preview frame after detection so overlay text stays readable
        display_frame = cv2.flip(frame, 1)

        cv2.putText(
            display_frame,
            prediction_text,
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            text_color,
            2
        )

        if status_text:
            cv2.putText(
                display_frame,
                status_text,
                (30, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                text_color,
                2
            )

        cv2.imshow("CareGesture Live Prediction", display_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()