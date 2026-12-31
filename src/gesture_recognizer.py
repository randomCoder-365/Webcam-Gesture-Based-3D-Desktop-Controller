
import math
from collections import deque, Counter


def distance(a, b):
    """Calculate the Euclidean distance between two points."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def joint_angle(a, b, c):
    """Calculate the angle ABC in degrees."""
    u = (a[0] - b[0], a[1] - b[1])
    v = (c[0] - b[0], c[1] - b[1])

    dot_product = u[0] * v[0] + u[1] * v[1]

    magnitude_u = math.hypot(*u)
    magnitude_v = math.hypot(*v)

    denominator = magnitude_u * magnitude_v

    if denominator < 1e-8:
        return 0.0

    cosine = dot_product / denominator
    cosine = max(-1.0, min(1.0, cosine))

    return math.degrees(math.acos(cosine))


class GestureRecognizer:

    def __init__(self):
        self.history = deque(maxlen=7)
        self.stable_gesture = "Unknown"

        self.pinch_threshold = 0.30
        self.angle_threshold = 160

    def finger_extended(self, points, mcp, pip, tip):
        angle = joint_angle(
            points[mcp],
            points[pip],
            points[tip]
        )

        return angle > self.angle_threshold

    def classify(self, landmarks, width, height):

        points = [
            (lm.x * width, lm.y * height)
            for lm in landmarks
        ]

        palm_size = distance(points[0], points[9])

        if palm_size < 1e-8:
            return "Unknown"

        pinch_ratio = (
            distance(points[4], points[8]) / palm_size
        )

        thumb = (
            joint_angle(points[2], points[3], points[4]) > 150
            and distance(points[4], points[5]) / palm_size > 0.45
        )

        index = self.finger_extended(points, 5, 6, 8)
        middle = self.finger_extended(points, 9, 10, 12)
        ring = self.finger_extended(points, 13, 14, 16)
        pinky = self.finger_extended(points, 17, 18, 20)

        if pinch_ratio < self.pinch_threshold:
            return "Pinch"

        if all([thumb, index, middle, ring, pinky]):
            return "Open Palm"

        if index and middle and not ring and not pinky:
            return "Peace Sign"

        if index and not middle and not ring and not pinky:
            return "Pointing"

        return "Unknown"

    def smooth(self, gesture):

        self.history.append(gesture)

        most_common, count = Counter(
            self.history
        ).most_common(1)[0]

        if count >= 5:
            self.stable_gesture = most_common

        return self.stable_gesture

    def reset(self):
        self.history.clear()
        self.stable_gesture = "Unknown"
