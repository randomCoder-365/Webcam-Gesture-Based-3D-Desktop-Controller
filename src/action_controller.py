import time
import pyautogui


class ActionController:

    def __init__(self, cooldown=0.8):

        self.cooldown = cooldown
        self.last_action_time = float("-inf")
        self.previous_gesture = "Unknown"
        self.enabled = False

        pyautogui.FAILSAFE = True

        self.gesture_actions = {
            "Pinch": "playpause",
            "Pointing": "right",
            "Peace Sign": "left"
        }

    def toggle(self):

        self.enabled = not self.enabled

        self.previous_gesture = "Unknown"

        return self.enabled

    def update(self, gesture):

        previous = self.previous_gesture
        self.previous_gesture = gesture

        if not self.enabled:
            return None

        if gesture == previous:
            return None

        if gesture not in self.gesture_actions:
            return None

        current_time = time.monotonic()

        if current_time - self.last_action_time < self.cooldown:
            return None

        key = self.gesture_actions[gesture]

        pyautogui.press(key)

        self.last_action_time = current_time

        return key

    def reset(self):

        self.previous_gesture = "Unknown"