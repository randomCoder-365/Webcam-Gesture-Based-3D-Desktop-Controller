
import cv2
import mediapipe as mp
import time

from pathlib import Path
from gesture_recognizer import GestureRecognizer
from action_controller import ActionController


MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "hand_landmarker.task"
)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def draw_hand(frame, landmarks):

    height, width = frame.shape[:2]

    points = [
        (int(lm.x * width), int(lm.y * height))
        for lm in landmarks
    ]

    for start, end in HAND_CONNECTIONS:
        cv2.line(
            frame,
            points[start],
            points[end],
            (0, 255, 0),
            2
        )

    for point in points:
        cv2.circle(
            frame, point, 4, (0, 0, 255), -1
        )


def main():

    recognizer = GestureRecognizer()
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        cap.release()
        return

    previous_time = time.perf_counter()
    last_timestamp = -1

    try:
        with HandLandmarker.create_from_options(options) as detector:

            controller= ActionController(cooldown=0.8)
            last_action="NONE"

            while True:

                success, frame = cap.read()

                if not success:
                    break

                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]

                rgb_frame = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                timestamp = max(
                    int(time.monotonic() * 1000),
                    last_timestamp + 1
                )

                last_timestamp = timestamp

                result = detector.detect_for_video(
                    mp_image, timestamp
                )

                raw_gesture = "No Hand"
                stable_gesture = "No Hand"

                if result.hand_landmarks:

                    landmarks = result.hand_landmarks[0]

                    draw_hand(frame, landmarks)

                    raw_gesture = recognizer.classify(
                        landmarks, width, height
                    )

                    stable_gesture = recognizer.smooth(
                        raw_gesture
                    )

                    action=controller.update(stable_gesture)

                    if action is not None:
                        last_action=action

                else:
                    controller.reset()

                current_time = time.perf_counter()

                fps = 1 / max(
                    current_time - previous_time, 1e-8
                )

                previous_time = current_time

                cv2.rectangle(
                    frame, (0, 0), (width, 185),
                    (30, 30, 30), -1
                )

                cv2.putText(
                    frame,
                    f"Gesture: {stable_gesture}",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85, (0, 255, 0), 2
                )

                cv2.putText(
                    frame,
                    f"Raw: {raw_gesture}",
                    (15, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 1
                )

                cv2.putText(
                    frame,
                    f"FPS: {fps:.1f}",
                    (15, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 1
                )

                status = "ON" if controller.enabled else "OFF"

                color =(
                    (0,255,0)
                    if controller.enabled
                    else (0,0,255)
                )

                cv2.putText(
                    frame,
                    f"Desktop Control: {status}",
                    (15,135),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    f"Last Action: {last_action}",
                    (15,170),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255,255,255),
                    2
                )

                cv2.imshow("Gesture Desktop Controller", frame)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                 break

                elif key == ord("e"):
                 controller.toggle()

                

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
