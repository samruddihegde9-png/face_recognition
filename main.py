import cv2
from deepface import DeepFace
import os
import time
from collections import deque

# ================= CONFIG =================

USE_WEBCAM = True  # False for CCTV

RTSP_URL = 0

DISTANCE_THRESHOLD = 0.33       # Lower = stricter
LOCK_CONFIRMATION_FRAMES = 3    # Frames required for grant
PROCESS_INTERVAL = 1.2          # Seconds between recognition attempts
POST_GRANT_DELAY = 3            # Pause after access granted

MODEL_NAME = "Facenet"

# ==========================================

# Video source
if USE_WEBCAM:
    cap = cv2.VideoCapture(0)
else:
    cap = cv2.VideoCapture(RTSP_URL)

distance_buffer = deque(maxlen=5)
locked_identity = None
lock_frames = 0
last_process_time = 0

print("AI Backend Running...")

while True:

    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.resize(frame, (640, 480))
    current_time = time.time()

    # Always show camera feed
    display_frame = frame.copy()

    # Only process every PROCESS_INTERVAL seconds
    if current_time - last_process_time >= PROCESS_INTERVAL:

        last_process_time = current_time

        try:
            results = DeepFace.find(
                img_path=frame,
                db_path="faces_db",
                model_name=MODEL_NAME,
                detector_backend="opencv",
                enforce_detection=False
            )

            if len(results) > 0 and not results[0].empty:

                best_match = results[0].iloc[0]
                identity_path = best_match["identity"]
                distance = best_match["distance"]

                name = os.path.basename(identity_path).split(".")[0]

                # ----- Smoothing -----
                distance_buffer.append(distance)
                avg_distance = sum(distance_buffer) / len(distance_buffer)

                # ----- Identity Lock Logic -----
                if locked_identity is None:
                    if avg_distance < DISTANCE_THRESHOLD:
                        locked_identity = name
                        lock_frames = 1
                else:
                    if name == locked_identity and avg_distance < DISTANCE_THRESHOLD:
                        lock_frames += 1
                    else:
                        locked_identity = None
                        lock_frames = 0

                status = "DENIED"

                if lock_frames >= LOCK_CONFIRMATION_FRAMES:
                    status = "GRANTED"
                    print("ACCESS GRANTED:", locked_identity)

                    time.sleep(POST_GRANT_DELAY)

                    locked_identity = None
                    lock_frames = 0
                    distance_buffer.clear()

                # ----- Display -----
                confidence_display = 1 - avg_distance
                color = (0, 255, 0) if status == "GRANTED" else (0, 0, 255)

                cv2.putText(display_frame, name,
                            (30, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            color,
                            2)

                cv2.putText(display_frame, f"Score: {confidence_display:.2f}",
                            (30, 80),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            color,
                            2)

                cv2.putText(display_frame, status,
                            (30, 120),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            color,
                            3)

        except Exception:
            pass

    cv2.imshow("AI Face Authentication", display_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()