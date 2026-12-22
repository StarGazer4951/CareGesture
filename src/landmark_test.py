import cv2
import mediapipe as mp

# MediaPipe setup
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=1
)

cap = cv2.VideoCapture(0)
last_timestamp = -1

with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        # Detect on the unflipped frame to match unflipped training images
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int(cv2.getTickCount() / cv2.getTickFrequency() * 1000)
        if timestamp <= last_timestamp:
            timestamp = last_timestamp + 1
        last_timestamp = timestamp

        result = landmarker.detect_for_video(
            image,
            timestamp
        )

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            # Match training feature order: x0-x20, y0-y20, z0-z20
            x_values = [point.x for point in hand]
            y_values = [point.y for point in hand]
            z_values = [point.z for point in hand]
            features = x_values + y_values + z_values

            print("Total features:", len(features))
            print("First 9 values (x0-x8):", features[:9])
            print("Sample y0, z0:", features[21], features[42])

            break

        # Mirror only the preview frame for display
        display_frame = cv2.flip(frame, 1)
        cv2.imshow("CareGesture", display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()