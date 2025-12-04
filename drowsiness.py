import cv2
import mediapipe as mp
from playsound import playsound
import threading

def play_alarm():
    playsound("mixkit-classic-alarm-995.wav")

mp_face_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1)
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
EAR_THRESH = 0.25
FRAME_THRESH = 15

def dist(a,b): return ((a[0]-b[0])**2+(a[1]-b[1])**2)**0.5
def ear(lm, idx):
    p = [lm[i] for i in idx]
    return (dist(p[1],p[5])+dist(p[2],p[4]))/(2*dist(p[0],p[3]))

cap = cv2.VideoCapture(0)
count = 0
alarm_on = False

while True:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame,1)
    h,w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = mp_face_mesh.process(rgb)

    if results.multi_face_landmarks:
        lm = [(int(p.x*w), int(p.y*h)) for p in results.multi_face_landmarks[0].landmark]
        eye_ear = (ear(lm, LEFT_EYE)+ear(lm, RIGHT_EYE))/2
        cv2.putText(frame, f'EAR:{eye_ear:.2f}', (30,30),0,0.7,(0,255,0),2)

        if eye_ear < EAR_THRESH:
            count += 1
            if count >= FRAME_THRESH and not alarm_on:
                alarm_on = True
                threading.Thread(target=play_alarm, daemon=True).start()
            if alarm_on:
                cv2.putText(frame,"DROWSINESS ALERT!",(100,100),0,1.5,(0,0,255),3)
        else:
            count = 0
            alarm_on = False

        for i in LEFT_EYE+RIGHT_EYE:
            cv2.circle(frame, lm[i], 2, (255,0,0), -1)

    cv2.imshow("Drowsiness Detection", frame)
    if cv2.waitKey(1) & 0xFF == 27: break

cap.release()
cv2.destroyAllWindows()
