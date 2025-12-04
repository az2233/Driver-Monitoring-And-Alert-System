import cv2
import mediapipe as mp
import time
from playsound import playsound
import threading

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1)

# Alarm function plays sound in a separate thread to avoid blocking
def play_alarm():
    def sound():
        playsound("mixkit-classic-alarm-995.wav")
    threading.Thread(target=sound, daemon=True).start()

# Threshold: seconds of no face before alarm triggers
FACE_ABSENCE_THRESHOLD = 5

def main():
    cap = cv2.VideoCapture(0)
    last_seen_time = time.time()
    alarm_triggered = False

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = mp_face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:
            # Face detected, reset timer and alarm flag
            last_seen_time = time.time()
            alarm_triggered = False
            cv2.putText(frame, "Face detected", (30, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 0), 2)
        else:
            # No face detected, check duration
            elapsed = time.time() - last_seen_time
            cv2.putText(frame, f"No face detected: {elapsed:.1f}s", (30, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            if elapsed > FACE_ABSENCE_THRESHOLD and not alarm_triggered:
                print("🚨 No face detected for 5 seconds! Alarm triggered!")
                play_alarm()
                alarm_triggered = True

        cv2.imshow("Face Absence Detection", frame)

        # Press ESC to quit
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
