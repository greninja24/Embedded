import cv2
import os
import time

# ─── CONFIG ────────────────────────────────────────────────────────────────────
STREAM_URL = "http://192.168.155.179:5000/video"   # your Flask stream
TARGET_SIZE = (160, 160)                            # FaceNet input size
MIN_IMAGES  = 80                                    # images to collect per person
# ───────────────────────────────────────────────────────────────────────────────

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

name = input("Enter person name: ").strip()
output_dir = os.path.join("dataset", name)
os.makedirs(output_dir, exist_ok=True)

cap = cv2.VideoCapture(STREAM_URL)
if not cap.isOpened():
    print("[ERROR] Cannot open stream:", STREAM_URL)
    exit()

count = 0
last_saved = 0
SAVE_INTERVAL = 0.15   # seconds between saves (avoid near-duplicate frames)

print(f"[INFO] Collecting {MIN_IMAGES} images for '{name}'. Move your head slightly.")
print("[INFO] Press Q to quit early.\n")

while count < MIN_IMAGES:
    ret, frame = cap.read()
    if not ret:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))

    for (x, y, w, h) in faces:
        now = time.time()
        if now - last_saved < SAVE_INTERVAL:
            continue                          # skip near-duplicate frame

        # ── Normalize face ──────────────────────────────────────────────────
        face_gray = gray[y:y+h, x:x+w]
        face_gray = cv2.resize(face_gray, TARGET_SIZE)
        face_gray = cv2.equalizeHist(face_gray)       # fix lighting variation
        # ────────────────────────────────────────────────────────────────────

        filename = os.path.join(output_dir, f"{name}_{count:04d}.jpg")
        cv2.imwrite(filename, face_gray)
        count += 1
        last_saved = now

        # Visual feedback
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 80), 2)
        cv2.putText(frame, f"Saved {count}/{MIN_IMAGES}", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 80), 2)

    cv2.imshow("Capture — press Q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"\n[DONE] Saved {count} images to '{output_dir}'")
