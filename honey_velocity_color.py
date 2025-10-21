import cv2
import numpy as np
import os

def measure_honey_speed(video_path, start_line_y, end_line_y, save_dir="output_frames 311", save_video=True):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    start_frame, end_frame = None, None
    lower_hsv = np.array([16, 30, 70])   # honey color lower
    upper_hsv = np.array([30, 70, 190])  # honey color upper

    frame_idx = 0
    speed = None

    os.makedirs(save_dir, exist_ok=True)

    # ---- Video Writer ----
    if save_video:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_path = os.path.join(save_dir, "honey_tracking_output311.mp4")
        out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
    else:
        out = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lower_hsv, upper_hsv)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for c in contours:
            area = cv2.contourArea(c)
            if 30 < area < 2000:  # filter small noise
                M = cv2.moments(c)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])

                    # Mark droplet
                    cv2.circle(frame, (cx, cy), 6, (0, 255, 255), -1)

                    # Check start line crossing
                    if start_frame is None and cy >= start_line_y:
                        start_frame = frame_idx
                        cv2.imwrite(f"{save_dir}/start_frame_{frame_idx}.jpg", frame)
                        print(f"Start detected at frame {start_frame}")

                    # Check end line crossing
                    if start_frame is not None and end_frame is None and cy >= end_line_y:
                        end_frame = frame_idx
                        cv2.imwrite(f"{save_dir}/end_frame_{frame_idx}.jpg", frame)
                        print(f"End detected at frame {end_frame}")

        # Draw start & end lines
        cv2.line(frame, (0, start_line_y), (width, start_line_y), (0, 255, 0), 2)
        cv2.line(frame, (0, end_line_y), (width, end_line_y), (0, 0, 255), 2)

        # Save intermediate tracking frames every N frames
        if frame_idx % 50 == 0:
            cv2.imwrite(f"{save_dir}/tracking_{frame_idx}.jpg", frame)

        # Write frame to output video
        if save_video and out is not None:
            out.write(frame)

        # Show the video window (optional)
        cv2.imshow("Honey Tracking", frame)
        if cv2.waitKey(30) & 0xFF == 27:  # ESC to stop early
            break

        frame_idx += 1

    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()

    # ---- Speed Calculation ----
    if start_frame is not None and end_frame is not None:
        time_taken = (end_frame - start_frame) / fps
        distance_pixels = end_line_y - start_line_y
        speed = distance_pixels / time_taken
        print(f"\nHoney speed = {speed:.2f} pixels/sec (calibrate for real units)")
        print(f"Video with tracking saved at: {out_path}")
    else:
        print("Could not detect honey crossing both lines.")

    return speed


# ---------------- RUN ----------------
video_file = "F311.mp4"
start_line_y = 350
end_line_y = 700

honey_speed = measure_honey_speed(video_file, start_line_y, end_line_y)
