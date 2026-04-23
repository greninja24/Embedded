# recognize.py
import cv2, numpy as np

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("model.yml")
label_map = np.load("labels.npy", allow_pickle=True).item()

cam = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

while True:
    ret, frame = cam.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200,200))

        label, confidence = recognizer.predict(face)

        # LBPH: lower = better
        if confidence < 70:
            name = label_map[label]
            text = f"{name} ({confidence:.1f})"
        else:
            text = "Unknown"

        cv2.putText(frame, text, (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

    cv2.imshow("Recognize", frame)
    if cv2.waitKey(1) == 27:
        break

cam.release()
cv2.destroyAllWindows()