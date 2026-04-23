import cv2
import os
import json
import numpy as np
import serial
import time

# ================= CONFIG =================
DATASET = "dataset"
MODEL = "model.yml"
LABELS = "labels.npy"
USERS_DB = "users.json"

CAM_RES = (320, 240)
IMG_SIZE = (200, 200)
MAX_IMAGES = 50

ser = serial.Serial('COM5', 9600)  # change for Pi: '/dev/serial0'

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# ================= DATABASE =================
def load_users():
    if not os.path.exists(USERS_DB):
        return {}
    with open(USERS_DB, "r") as f:
        return json.load(f)

def save_users(data):
    with open(USERS_DB, "w") as f:
        json.dump(data, f, indent=4)

def get_next_id(users):
    if not users:
        return 1
    return max(int(k) for k in users.keys()) + 1

# ================= UART =================
def send_user_id(user_id, command):
    byte = (user_id << 4) | command
    ser.write(bytes([byte]))
    print(f"Sent: {hex(byte)}")

def send_pin(pin):
    for i, digit in enumerate(pin):
        ser.write(bytes([0xA0 + int(digit)]))
        time.sleep(0.1)

# ================= ENROLL =================
def enroll_user():
    users = load_users()

    name = input("Enter name: ")
    pin = input("Enter 4-digit PIN: ")

    user_id = get_next_id(users)

    # Save in DB
    users[str(user_id)] = {"name": name, "pin": pin}
    save_users(users)

    # Capture faces
    path = os.path.join(DATASET, name)
    os.makedirs(path, exist_ok=True)

    cam = cv2.VideoCapture(0)
    cam.set(3, CAM_RES[0])
    cam.set(4, CAM_RES[1])

    count = 0

    while True:
        ret, frame = cam.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x,y,w,h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, IMG_SIZE)

            cv2.imwrite(f"{path}/{count}.jpg", face)
            count += 1

            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

        cv2.imshow("Enroll", frame)

        if cv2.waitKey(1) == 27 or count >= MAX_IMAGES:
            break

    cam.release()
    cv2.destroyAllWindows()

    # Train after capture
    train_model()

    # Send to FPGA
    send_user_id(user_id, 0x1)  # ENROLL
    send_pin(pin)

    print(f"[INFO] User {name} enrolled with ID {user_id}")

# ================= TRAIN =================
def train_model():
    faces = []
    labels = []
    label_map = {}
    label_id = 0

    for person in os.listdir(DATASET):
        person_path = os.path.join(DATASET, person)
        if not os.path.isdir(person_path):
            continue

        label_map[label_id] = person

        for img in os.listdir(person_path):
            img_path = os.path.join(person_path, img)
            gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue

            faces.append(gray)
            labels.append(label_id)

        label_id += 1

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    recognizer.save(MODEL)

    np.save(LABELS, label_map)

    print("[INFO] Training complete")

# ================= RECOGNITION =================
def recognize():
    users = load_users()

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL)

    label_map = np.load(LABELS, allow_pickle=True).item()

    cam = cv2.VideoCapture(0)
    cam.set(3, CAM_RES[0])
    cam.set(4, CAM_RES[1])

    last_sent = None

    while True:
        ret, frame = cam.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x,y,w,h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, IMG_SIZE)

            label, confidence = recognizer.predict(face)

            if confidence < 70:
                name = label_map[label]

                # find user_id
                user_id = None
                for uid, info in users.items():
                    if info["name"] == name:
                        user_id = int(uid)
                        break

                if user_id and last_sent != user_id:
                    send_user_id(user_id, 0x2)  # FACE_OK
                    last_sent = user_id

                text = name
            else:
                text = "Unknown"

            cv2.putText(frame, text, (x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

        cv2.imshow("Recognize", frame)

        if cv2.waitKey(1) == 27:
            break

    cam.release()
    cv2.destroyAllWindows()

# ================= MAIN =================
def main():
    print("\n1. Enroll User")
    print("2. Recognize")

    choice = input("Enter choice: ")

    if choice == "1":
        enroll_user()
    elif choice == "2":
        recognize()

if __name__ == "__main__":
    main()