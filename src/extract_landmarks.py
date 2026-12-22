import cv2
import mediapipe as mp
import pandas as pd
from pathlib import Path
import time

# Project paths
DATASET_DIR = Path("dataset")
MODEL_PATH = "hand_landmarker.task"

# Gesture classes and their meanings
GESTURES = {
    "palm": "help",
    "call": "call_caregiver",
    "like": "comfort",
    "dislike": "discomfort",
    "fist": "food",
    "three": "water"
}

# MediaPipe configuration
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.IMAGE,
    num_hands=1
)

results_data = []
failed = []

with HandLandmarker.create_from_options(options) as landmarker:

    for folder, meaning in GESTURES.items():

        folder_path = DATASET_DIR / folder

        images = list(folder_path.glob("*"))

        # Use all available images
        images = [
            img for img in folder_path.iterdir()
            if img.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ]

        print(f"\nProcessing {folder}...")

        for image_path in images:
            print(f"Processing {image_path.name} ({len(results_data)} successful so far)")

            image = cv2.imread(str(image_path))

            if image is None:
                failed.append((str(image_path), "unreadable"))
                continue

            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            result = landmarker.detect(mp_image)

            if result.hand_landmarks:

                hand = result.hand_landmarks[0]

                x_values = []
                y_values = []
                z_values = []

                for point in hand:
                    x_values.append(point.x)
                    y_values.append(point.y)
                    z_values.append(point.z)

                features = x_values + y_values + z_values

                row = features + [folder, meaning, image_path.name]

                results_data.append(row)

            else:
                failed.append((str(image_path), "no_hand_detected"))

        print(f"Completed {folder}")

# Save extracted features
columns = (
    [f"{axis}{i}" for axis in ["x", "y", "z"] for i in range(21)]
    + ["label", "meaning", "filename"]
)

df = pd.DataFrame(results_data, columns=columns)
if df.empty:
    raise ValueError("No hand landmarks were extracted. Check the dataset and MediaPipe model.")

output_path = DATASET_DIR / "caregesture_full.csv"
df.to_csv(output_path, index=False)

print("\n--- EXTRACTION SUMMARY ---")
print("Successful detections:", len(df))
print("Failed detections:", len(failed))
print("Saved to:", output_path)

print("\nGesture distribution:")
print(df["meaning"].value_counts())

print("\nFailure reasons:")
print(pd.Series([reason for _, reason in failed]).value_counts())