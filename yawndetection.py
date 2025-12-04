import cv2
import mediapipe as mp
from playsound import playsound
import threading
import time

def play_alarm():
    threading.Thread(target=playsound, args=("mixkit-classic-alarm-995.wav",), daemon=True).start()

mp_face_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1)
indexofmouth = [13, 14, 78, 308]
threshold = 0.6

def distance(d1, d2):
    return ((d1[0] - d2[0])**2 + (d1[1] - d2[1])**2)**0.5

def mouthaspectratio(landmark, index):
    p = [(landmark[i].x, landmark[i].y) for i in index]
    return distance(p[0], p[1]) / distance(p[2], p[3])

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

alarm = False
alarm_cooldown = 5  # seconds
last_alarm_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = mp_face_mesh.process(rgb)

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        mar = mouthaspectratio(landmarks, indexofmouth)

        if mar > threshold:
            current_time = time.time()
            if not alarm or (current_time - last_alarm_time > alarm_cooldown):
                alarm = True
                last_alarm_time = current_time
                play_alarm()
            cv2.putText(frame, "YAWN ALERT!", (100, 100), cv2.FONT_HERSHEY_SIMPLEX,
                        1.5, (0, 0, 255), 3)
        else:
            alarm = False

    cv2.imshow("Yawning Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
