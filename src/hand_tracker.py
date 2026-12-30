
import cv2
import mediapipe as mp
import time
from pathlib import Path

# Locate the pretrained model
MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "hand_landmarker.task"
)

# Define connections between hand landmarks
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# Configure MediaPipe
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# Initialise webcam
cap = cv2.VideoCapture(2)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

previous_time = time.perf_counter()
last_timestamp = -1

try:
    with mp.tasks.vision.HandLandmarker.create_from_options(
        options
    ) as detector:

        while True:

            success, frame = cap.read()

            if not success:
                break

            # Mirror the image
            frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]

            # Convert BGR image to RGB
            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            # Create a MediaPipe image
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Generate an increasing timestamp
            timestamp = int(time.monotonic() * 1000)
            timestamp = max(timestamp, last_timestamp + 1)
            last_timestamp = timestamp

            # Perform hand landmark inference
            result = detector.detect_for_video(
                mp_image, timestamp
            )

            # Process detected hands
            for hand_landmarks in result.hand_landmarks:

                points = []

                for landmark in hand_landmarks:

                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    points.append((x, y))

                # Draw skeleton connections
                for start, end in HAND_CONNECTIONS:

                    cv2.line(
                        frame,
                        points[start],
                        points[end],
                        (0, 255, 0),
                        2
                    )

                # Draw individual landmarks
                for x, y in points:

                    cv2.circle(
                        frame,
                        (x, y),
                        5,
                        (0, 0, 255),
                        -1
                    )

            # Calculate FPS
            current_time = time.perf_counter()

            elapsed_time = current_time - previous_time
            fps = 1 / max(elapsed_time, 0.000001)

            previous_time = current_time

            # Display FPS
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            # Display number of detected hands
            cv2.putText(
                frame,
                f"Hands: {len(result.hand_landmarks)}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow("Hand Tracking", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()
