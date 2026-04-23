import cv2
import os
import time
import numpy as np
from picamera2 import Picamera2

# ── Config ────────────────────────────────────────────────────────────────────
DATASET_DIR   = "dataset"
FACE_SIZE     = (100, 100)      # consistent size for all saved crops
MIN_FACE_PX   = 60              # ignore detections smaller than this (noise)
CAPTURE_DELAY = 0.4             # seconds between saves — prevents duplicates
TARGET_COUNT  = 100             # stop after this many images per person
CONF_THRESH   = 0.55            # DNN detector confidence threshold

PROTO   = "deploy.prototxt"
MODEL   = "res10_300x300_ssd_iter_140000.caffemodel"
# Download both from:
# https://github.com/opencv/opencv/tree/master/samples/dnn/face_detector
# ─────────────────────────────────────────────────────────────────────────────

def load_detector():
    if not os.path.exists(PROTO) or not os.path.exists(MODEL):
        print("DNN model files not found. Falling back to Haar cascade.")
        cc = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        return ("haar", cc)
    net = cv2.dnn.readNetFromCaffe(PROTO, MODEL)
    return ("dnn", net)


def detect_faces_dnn(net, frame, conf_thresh):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)), 1.0,
        (300, 300), (104.0, 177.0, 123.0)
    )
    net.setInput(blob)
    dets = net.forward()
    faces = []
    for i in range(dets.shape[2]):
        if dets[0, 0, i, 2] < conf_thresh:
            continue
        box = dets[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype(int)
        x1, y1 = max(0, x1 - 10), max(0, y1 - 10)
        x2, y2 = min(w, x2 + 10), min(h, y2 + 10)
        if (x2 - x1) >= MIN_FACE_PX and (y2 - y1) >= MIN_FACE_PX:
            faces.append((x1, y1, x2 - x1, y2 - y1))
    return faces


def detect_faces_haar(cascade, gray):
    faces = cascade.detectMultiScale(
        gray, scaleFactor=1.05, minNeighbors=6,
        minSize=(MIN_FACE_PX, MIN_FACE_PX)
    )
    return list(faces) if len(faces) > 0 else []


def preprocess_face(bgr_crop):
    """Convert crop → grayscale → CLAHE equalized → fixed size."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray  = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    eq    = clahe.apply(gray)
    return cv2.resize(eq, FACE_SIZE)


def main():
    name = input("Enter person's name: ").strip()
    if not name:
        print("Name cannot be empty.")
        return

    out_dir = os.path.join(DATASET_DIR, name)
    os.makedirs(out_dir, exist_ok=True)

    # Count already-captured images so we can resume
    existing = len([f for f in os.listdir(out_dir) if f.endswith(".jpg")])
    count    = existing
    print(f"Resuming from {existing} existing images. Target: {TARGET_COUNT}")

    detector_type, detector = load_detector()
    print(f"Detector: {detector_type.upper()}")

    picam2 = Picamera2()
    picam2.configure(
        picam2.create_preview_configuration(
            main={"format": "RGB888", "size": (640, 480)}  # RGB888, not XRGB
        )
    )
    picam2.start()
    time.sleep(1.0)  # warm-up

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    last_save = 0.0

    print(f"\nCapturing for '{name}'. Press 'q' to quit early.")
    print("Move your head slightly between captures for variety.\n")

    while count < TARGET_COUNT:
        frame = picam2.capture_array()
        gray  = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

        if detector_type == "dnn":
            faces = detect_faces_dnn(detector, frame, CONF_THRESH)
        else:
            faces = detect_faces_haar(detector, clahe.apply(gray))

        now = time.time()
        for (x, y, w, h) in faces[:1]:  # capture only the largest/first face
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            if (now - last_save) >= CAPTURE_DELAY:
                crop      = frame[y:y+h, x:x+w]
                processed = preprocess_face(crop)

                # Blur check — skip if image is too blurry (Laplacian variance)
                blur_score = cv2.Laplacian(processed, cv2.CV_64F).var()
                if blur_score < 40:
                    cv2.putText(frame, "Too blurry, hold still",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 0, 255), 2)
                else:
                    filename = os.path.join(out_dir, f"{name}_{count:04d}.jpg")
                    cv2.imwrite(filename, processed)
                    count    += 1
                    last_save = now
                    print(f"  Saved {count}/{TARGET_COUNT}  blur={blur_score:.1f}")

        # HUD
        cv2.putText(frame, f"{count}/{TARGET_COUNT} captured",
                    (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.imshow("Dataset Capture", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    picam2.stop()
    cv2.destroyAllWindows()
    print(f"\nDone. {count} images saved to '{out_dir}'")


if __name__ == "__main__":
    main()