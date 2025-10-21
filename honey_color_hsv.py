import cv2
import numpy as np

# Load video
cap = cv2.VideoCapture("F11.mp4")

while True:
    ret, frame = cap.read()
    if not ret:
        print("End of video")
        break

    cv2.imshow("Video", frame)
    key = cv2.waitKey(30) & 0xFF

    if key == ord("s"):  # Press 's' to select ROI on current frame
        roi = cv2.selectROI("Select Area", frame, fromCenter=False, showCrosshair=True)
        x, y, w, h = roi
        selected_area = frame[y:y+h, x:x+w]

        # color detection and Convert to HSV
        hsv_area = cv2.cvtColor(selected_area, cv2.COLOR_BGR2HSV)

        # Calculate mean HSV
        mean_h = np.mean(hsv_area[:, :, 0])
        mean_s = np.mean(hsv_area[:, :, 1])
        mean_v = np.mean(hsv_area[:, :, 2])
        print(f"Selected area mean HSV: ({mean_h:.1f}, {mean_s:.1f}, {mean_v:.1f})")

        # Optional: visualize selection
        
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.imshow("Selected Area", frame)
        cv2.waitKey(0)

    elif key == ord("q"):  # Press 'q' to quit
        break

cap.release()
cv2.destroyAllWindows()
