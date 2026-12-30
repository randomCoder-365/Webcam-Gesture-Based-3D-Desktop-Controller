
import cv2

# Initialise the webcam
cap = cv2.VideoCapture(2)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

while True:

    # Capture a frame
    success, frame = cap.read()

    if not success:
        print("Error: Could not read frame.")
        break

    # Mirror the webcam feed
    frame = cv2.flip(frame, 1)

    # Display the frame
    cv2.imshow("Webcam Test", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
