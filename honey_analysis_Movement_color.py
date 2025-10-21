import cv2
import numpy as np
import matplotlib.pyplot as plt

# -------------------- Background Subtractor --------------------
fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=False)

# -------------------- Frame Processing Function --------------------
def process_frame(frame):
    # ---------------- Background Removal (motion detection) ----------------
    fgmask = fgbg.apply(frame)
    fgmask = cv2.medianBlur(fgmask, 5)
    fgmask = cv2.erode(fgmask, None, iterations=2)
    fgmask = cv2.dilate(fgmask, None, iterations=2)

    # ---------------- Color Detection (Honey-like) ----------------
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Apply Gaussian blur to smooth colors
    hsv_blur = cv2.GaussianBlur(hsv, (7, 7), 0)

    # Adjust HSV range for honey color
    lower = np.array([18, 140, 160])
    upper = np.array([20, 160, 190])
    color_mask = cv2.inRange(hsv_blur, lower, upper)

    # Morphological operations to clean mask
    kernel = np.ones((3, 3), np.uint8)
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel)
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel)

    # ---------------- Combine motion + color ----------------
    combined_mask = cv2.bitwise_and(fgmask, color_mask)

    # ---------------- Optional: Canny edges to enhance droplets ----------------
    edges = cv2.Canny(color_mask, 50, 150)
    combined_mask = cv2.bitwise_or(combined_mask, edges)

    # ---------------- Apply mask to original frame ----------------
    processed_frame = cv2.bitwise_and(frame, frame, mask=combined_mask)

    # ---------------- Contour Detection ----------------
    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 50:  # filter small noise
            # Draw bounding box
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(processed_frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
            # Optional: draw contour
            # cv2.drawContours(processed_frame, [cnt], 0, (0, 255, 0), 1)

    return processed_frame

# -------------------- Video Processing --------------------
video_file = "F11.mp4"
cap = cv2.VideoCapture(video_file)

frames_to_show = [1, 1.5, 2, 3]  # seconds
fps = cap.get(cv2.CAP_PROP_FPS)
frames_list = []

for t in frames_to_show:
    frame_no = int(t * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    ret, frame = cap.read()
    if ret:
        processed = process_frame(frame)
        frames_list.append((frame, processed))

cap.release()

# -------------------- Display Frames --------------------
plt.figure(figsize=(15, 5))
for i, (orig, proc) in enumerate(frames_list):
    orig_rgb = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
    proc_rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)

    plt.subplot(2, len(frames_list), i+1)
    plt.imshow(orig_rgb)
    plt.title(f"Original t={frames_to_show[i]}s")
    plt.axis("off")

    plt.subplot(2, len(frames_list), i+1+len(frames_list))
    plt.imshow(proc_rgb)
    plt.title(f"Processed t={frames_to_show[i]}s")
    plt.axis("off")

plt.tight_layout()
plt.show()
