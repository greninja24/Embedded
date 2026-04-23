import cv2
import json
import time
import numpy as np
from picamera2 import Picamera2

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH  = "trainer.yml"
LABELS_PATH = "labels.json"
FACE_SIZE   = (100, 100)
CONF_HIGH   = 52    # below this → confirmed match
CONF_LOW    = 78    # below this → uncertain; above → unknown

DETECT_EVERY  = 3   # run full DNN detection every N frames (skip others)
PROCESS_WIDTH = 320 # resize frame before detection for speed

PROTO  = "deploy.prototxt"
MODEL  = "res10_300x300_ssd_iter_140000.caffemodel"
# ─────────────────────────────────────────────────────────────────────────────

# ── Smoothing: track last N predictions per face region ──────────────────────
SMOOTH_WINDOW = 5  # vote over last N frames before committing a label

class PredictionSmoother:
    def __init__(self, window=SMOOTH_WINDOW):
        self.window  = window
        self.history = []   # list of (name, distance)

    def update(self, name, distance):
        self.history.append((name, distance))
        if len(self.history) > self.window:
            self.history.pop(0)

    def get_stable(self):
        """Return the majority-vote name and mean distance."""
        if not self.history:
            return "Unknown", 999
        names     = [h[0] for h in self.history]
        distances = [h[1] for h in self.history]
        majority  = max(set(names), key=names.count)
        mean_dist = np.mean(distances)
        return majority, mean_dist


def load_models():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)

    with open(LABELS_PATH, "r") as f:
        raw = json.load(f)
    label_map = {int(k): v for k, v in raw.items()}

    if not (os.path.exists(PROTO) and os.path.exists(MODEL)):
        print("DNN files missing — falling back to Haar cascade")
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        return recognizer, label_map, ("haar", cascade)

    net = cv2.dnn.readNetFromCaffe(PROTO, MODEL)
    return recognizer, label_map, ("dnn", net)


def detect_dnn(net, frame, conf_thresh=0.55):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)), 1.0,
        (300, 300), (104.0, 177.0, 123.0)
    )
    net.setInput(blob)
    dets  = net.forward()
    faces = []
    for i in range(dets.shape[2]):
        if dets[0, 0, i, 2] < conf_thresh:
            continue
        box = dets[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if (x2 - x1) > 40 and (y2 - y1) > 40:
            faces.append((x1, y1, x2 - x1, y2 - y1))
    return faces


def detect_haar(cascade, gray):
    faces = cascade.detectMultiScale(
        gray, scaleFactor=1.05, minNeighbors=6, minSize=(50, 50)
    )
    return list(faces) if len(faces) > 0 else []


def preprocess_face(frame, x, y, w, h):
    """Extract ROI → gray → CLAHE → resize to model input size."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    roi   = frame[y:y+h, x:x+w]
    if roi.size == 0:
        return None
    if len(roi.shape) == 3:
        roi = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    roi = clahe.apply(roi)
    return cv2.resize(roi, FACE_SIZE)


def confidence_label(name, dist):
    if dist < CONF_HIGH:
        return name, (0, 220, 0)          # green — confirmed
    elif dist < CONF_LOW:
        return f"{name}?", (0, 180, 255)  # amber — uncertain
    else:
        return "Unknown", (0, 0, 220)     # red — no match


def draw_result(frame, x, y, w, h, label, color, dist):
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv2.putText(frame, f"{label} [{dist:.0f}]",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


import os

def main():
    recognizer, label_map, (det_type, detector) = load_models()
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    picam2 = Picamera2()
    picam2.configure(
        picam2.create_preview_configuration(
            main={"format": "RGB888", "size": (640, 480)}
        )
    )
    picam2.start()
    time.sleep(0.5)

    print(f"Running with {det_type.upper()} detector. Press Esc to quit.")

    frame_idx  = 0
    last_faces = []              # cached face positions between detect frames
    smoothers  = {}              # one PredictionSmoother per tracked face slot
    fps_timer  = time.time()
    fps        = 0.0

    while True:
        frame     = picam2.capture_array()   # RGB888
        frame_idx += 1

        # ── Detection (every DETECT_EVERY frames) ────────────────────────────
        if frame_idx % DETECT_EVERY == 0:
            # Detect on a smaller frame for speed, then scale coords back
            scale  = frame.shape[1] / PROCESS_WIDTH
            small  = cv2.resize(frame, (PROCESS_WIDTH,
                                        int(frame.shape[0] / scale)))
            gray_s = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

            if det_type == "dnn":
                raw = detect_dnn(detector, small)
            else:
                raw = detect_haar(detector, clahe.apply(gray_s))

            last_faces = [
                (int(x * scale), int(y * scale),
                 int(w * scale), int(h * scale))
                for (x, y, w, h) in raw
            ]

            # Reset smoothers for face count changes
            if len(last_faces) != len(smoothers):
                smoothers = {i: PredictionSmoother() for i in range(len(last_faces))}

        # ── Recognition on cached face positions ─────────────────────────────
        display = frame.copy()
        for i, (x, y, w, h) in enumerate(last_faces):
            face = preprocess_face(frame, x, y, w, h)
            if face is None:
                continue

            label_id, dist = recognizer.predict(face)
            raw_name       = label_map.get(label_id, "Unknown")

            # Apply threshold before smoothing
            if dist > CONF_LOW:
                raw_name = "Unknown"

            smoother = smoothers.get(i)
            if smoother:
                smoother.update(raw_name, dist)
                stable_name, stable_dist = smoother.get_stable()
            else:
                stable_name, stable_dist = raw_name, dist

            label, color = confidence_label(stable_name, stable_dist)
            draw_result(display, x, y, w, h, label, color, stable_dist)

        # ── FPS counter ───────────────────────────────────────────────────────
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - fps_timer, 1e-6))
        fps_timer = now
        cv2.putText(display, f"FPS: {fps:.1f}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 0), 2)

        # Convert RGB → BGR for display
        cv2.imshow("Face Recognition", cv2.cvtColor(display, cv2.COLOR_RGB2BGR))
        if cv2.waitKey(1) & 0xFF == 27:
            break

    picam2.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()