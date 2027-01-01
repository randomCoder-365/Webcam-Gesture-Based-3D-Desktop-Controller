import time
import pyautogui

pyautogui.FAILSAFE = True

print("Program started successfully.")

for i in range(10, 0, -1):
    print(f"Typing will start in {i} seconds...")
    time.sleep(1)

print("Typing started.")

pyautogui.write("Hello, this is an automation test!", interval=0.2)

pyautogui.press("enter")

print("Typing completed.")