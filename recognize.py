"""
recognize.py — Real-time face recognition via DeepFace embeddings.

Pipeline:
    Laptop cam → Flask stream → WiFi → Pi → OpenCV detect → DeepFace embed → cosine match

Requirements:
    pip install deepface tf-keras opencv-python-headless
"""

import cv2
import json
import time
import numpy as np
from deepface import DeepFace

# ─── CONFIG ────────────────────────────────────────────────────────────────────
STREAM_URL       = "http://192.168.155.179:5000/video"
EMBEDDINGS_FILE  = "embeddings.json"
MODEL_NAME       = "Facenet512"
SIMILARITY_THRESHOLD = 0.68     # cosine similarity — HIGHER = stricter match
                                 # tune between 0.60 (loose) – 0.75 (strict)
PROCESS_EVERY_N  = 3            # run DeepFace only every N frames (saves CPU)
# ───────────────────────────────────────────────────────────────────────────────


# ── Load embeddings ────────────────────────────────────────────────────────────
with open(EMBEDDINGS_FILE, "r") as f:
    raw = json.load(f)

db: dict[str, np.ndarray] = {
    name: np.array(vec) for name, vec in raw.items()
}
print(f"[INFO] Loaded {len(db)} enrolled identities: {list(db.keys())}")


# ── Helpers ────────────────────────────────────────────────────────────────────
def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def identify(face_bgr: np.ndarray) -> tuple[str, float]:
    """Return (name, confidence) for a cropped face image."""
    try:
        result = DeepFace.represent(
            img_path          = face_bgr,
            model_name        = MODEL_NAME,
            enforce_detection = False,
            detector_backend  = "skip"   # we've already detected, pass directly
        )
        query_vec = np.array(result[0]["embedding"])
        query_vec = query_vec / (np.linalg.norm(query_vec) + 1e-9)

        best_name  = "Unknown"
        best_score = 0.0

        for name, stored_vec in db.items():
            score = cosine_sim(query_vec, stored_vec)
            if score > best_score:
                best_score = score
                best_name  = name

        if best_score < SIMILARITY_THRESHOLD:
            return "Unknown", best_score

        return best_name, best_score

    except Exception as e:
        return "Error", 0.0


face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(STREAM_URL)
if not cap.isOpened():
    print("[ERROR] Cannot open stream:", STREAM_URL)
    exit()

# State cache — so we don't re-run DeepFace every frame
cached_results: list[tuple[int,int,int,int,str,float]] = []
frame_count = 0

print("[INFO] Starting recognition. Press ESC to quit.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        time.sleep(0.05)
        continue

    frame_count += 1
    display = frame.copy()

    # ── Detection + recognition (every N frames) ──────────────────────────────
    if frame_count % PROCESS_EVERY_N == 0:
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))

        cached_results = []
        for (x, y, w, h) in faces:
            # Crop + resize to 160×160 for FaceNet
            face_crop = frame[y:y+h, x:x+w]
            face_crop = cv2.resize(face_crop, (160, 160))

            name, score = identify(face_crop)
            cached_results.append((x, y, w, h, name, score))

    # ── Draw cached results on every frame (smooth display) ───────────────────
    for (x, y, w, h, name, score) in cached_results:
        color = (0, 255, 80) if name != "Unknown" else (0, 80, 255)

        cv2.rectangle(display, (x, y), (x+w, y+h), color, 2)

        label = f"{name}  {score:.2f}"
        cv2.putText(display, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

    # FPS counter
    cv2.putText(display, f"Frame {frame_count}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    cv2.imshow("Face Recognition — ESC to quit", display)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
