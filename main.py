import cv2
import mediapipe as mp
import numpy as np
import time
import threading
import os
import urllib.request

from config import CAMERA_INDEX, WINDOW_TITLE, SHOW_FPS, ENABLE_SOUND
from utils.drawing import draw_hud_brackets, draw_scanning_line, draw_hud_text, draw_no_subject
from utils.overlay import overlay_transparent, apply_skeleton_mode

if ENABLE_SOUND:
    try:
        import winsound
    except ImportError:
        ENABLE_SOUND = False

# Download MediaPipe face detection model if it doesn't exist
MODEL_PATH = "blaze_face_short_range.tflite"
if not os.path.exists(MODEL_PATH):
    print("Downloading MediaPipe Face Detection model...")
    url = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
    urllib.request.urlretrieve(url, MODEL_PATH)
    print("Download complete.")

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# MediaPipe Setup (Tasks API)
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.FaceDetectorOptions(base_options=base_options)
face_detector = vision.FaceDetector.create_from_options(options)

# Load Robot Face Image
ROBOT_IMAGE_PATH = os.path.join("public", "robot_face.png")
robot_image = cv2.imread(ROBOT_IMAGE_PATH, cv2.IMREAD_UNCHANGED)
if robot_image is None:
    print(f"Warning: Could not load {ROBOT_IMAGE_PATH}. Robot mode will show a placeholder rectangle.")

def _play_sound_thread():
    if ENABLE_SOUND:
        winsound.Beep(1000, 200) # Frequency 1000Hz, duration 200ms
        winsound.Beep(1200, 300)

def play_sound():
    threading.Thread(target=_play_sound_thread, daemon=True).start()

def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    
    cv2.namedWindow(WINDOW_TITLE, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(WINDOW_TITLE, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    print("AI Vision Scanner Started.")
    print("Press 1: Normal Scan Mode")
    print("Press 2: Robot Overlay Mode")
    print("Press 3: Skeleton Mode")
    print("Press Q or ESC: Quit")

    mode = 1 # 1: Normal, 2: Robot, 3: Skeleton
    prev_mode = 1
    
    scan_y = 0
    scan_dir = 1
    scan_speed = 5
    
    start_time = time.time()
    frames = 0
    fps = 0
    
    face_detected_time = None
    has_auto_triggered = False

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # Skeleton mode needs to process the whole frame first if active
        if mode == 3:
            display_frame = apply_skeleton_mode(frame)
        else:
            display_frame = frame.copy()

        # Convert the BGR image to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        
        results = face_detector.detect(mp_image)

        if results.detections:
            if face_detected_time is None:
                face_detected_time = time.time()
            elif not has_auto_triggered and mode == 1 and (time.time() - face_detected_time > 3.0):
                mode = 2
                has_auto_triggered = True

            for detection in results.detections:
                bbox = detection.bounding_box
                dx, dy, dw, dh = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height
                
                # Expand bounding box slightly
                padding = int(dw * 0.1)
                x = max(0, dx - padding)
                y = max(0, dy - int(dh*0.2)) # more padding on top for forehead
                box_w = min(w - x, dw + padding * 2)
                box_h = min(h - y, dh + int(dh*0.3))

                if mode == 1 or mode == 3:
                    # Update scanning line
                    scan_y += scan_speed * scan_dir
                    if scan_y >= box_h or scan_y <= 0:
                        scan_dir *= -1
                    
                    draw_hud_brackets(display_frame, x, y, box_w, box_h)
                    draw_scanning_line(display_frame, x, y, box_w, box_h, scan_y)
                    
                    hud_text = [
                        "SCANNING...",
                        "Identity: Human",
                        f"Target Acquired: {(detection.categories[0].score * 100):.1f}%",
                        f"Mode: {'AI Enhancement' if mode == 1 else 'Skeleton Scan'}"
                    ]
                    draw_hud_text(display_frame, hud_text, x, max(20, y - 90))
                    
                elif mode == 2:
                    if robot_image is not None:
                        # Resize robot face to match bounding box width (approximate)
                        scale = box_w / float(robot_image.shape[1])
                        new_h = int(robot_image.shape[0] * scale)
                        resized_robot = cv2.resize(robot_image, (box_w, new_h))
                        display_frame = overlay_transparent(display_frame, resized_robot, x, y)
                    else:
                        # Fallback if image not loaded
                        cv2.rectangle(display_frame, (x, y), (x+box_w, y+box_h), (0, 0, 255), 2)
                        cv2.putText(display_frame, "ROBOT MODE (NO IMAGE)", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        
                    hud_text = ["ROBOTIC OVERLAY ACTIVE", "Identity: Classified"]
                    draw_hud_text(display_frame, hud_text, x, max(20, y - 50), color=(0, 200, 255))
        else:
            # No face detected
            draw_no_subject(display_frame, w, h)
            face_detected_time = None
            has_auto_triggered = False

        if SHOW_FPS:
            frames += 1
            if time.time() - start_time > 1.0:
                fps = frames / (time.time() - start_time)
                frames = 0
                start_time = time.time()
            cv2.putText(display_frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow(WINDOW_TITLE, display_frame)

        key = cv2.waitKey(5) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('1'):
            mode = 1
        elif key == ord('2'):
            mode = 2
        elif key == ord('3'):
            mode = 3

        if mode != prev_mode:
            if mode == 2:
                play_sound()
            prev_mode = mode

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
