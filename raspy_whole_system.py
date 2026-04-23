#!/usr/bin/env python3
"""
============================================================
  Raspberry Pi Face Recognition + FPGA Authentication System
  File   : main_system.py
  Target : Raspberry Pi (any model with Camera Module)
  Deps   : opencv-contrib-python, numpy, picamera2, pyserial
============================================================

Install dependencies on the Pi:
    sudo apt update
    sudo apt install -y python3-picamera2 python3-opencv python3-serial python3-numpy
    pip3 install opencv-contrib-python   # if apt version lacks face module
"""

import cv2
import numpy as np
import os
import json
import serial
import time
import sys

# ─────────────────────────────────────────────────────────────
#  Try to import Picamera2 (Pi Camera Module v2/v3).
#  If unavailable (e.g., development machine), fall back to
#  cv2.VideoCapture so the code is still importable.
# ─────────────────────────────────────────────────────────────
try:
    from picamera2 import Picamera2
    PICAMERA2_AVAILABLE = True
except ImportError:
    PICAMERA2_AVAILABLE = False
    print("[WARN] picamera2 not found – will fall back to cv2.VideoCapture(0)")


# ════════════════════════════════════════════════════════════
#  CONFIGURATION  (edit these to suit your hardware)
# ════════════════════════════════════════════════════════════
DATASET_DIR      = "dataset"           # root folder for face images
USERS_JSON       = "users.json"        # {user_id: {name, pin}}
MODEL_FILE       = "model.yml"         # trained LBPH model
LABELS_FILE      = "labels.npy"        # label → name mapping

CASCADE_PATH     = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

CAPTURE_WIDTH    = 320                 # low resolution for Pi
CAPTURE_HEIGHT   = 240
FACE_SIZE        = (200, 200)          # resize before training/recognition

ENROLL_SAMPLES   = 60                  # number of face images to capture
CONFIDENCE_THRESH = 70                 # LBPH confidence: lower = better match

UART_PORT        = "/dev/serial0"      # Raspberry Pi hardware UART
UART_BAUD        = 9600
UART_TIMEOUT     = 1                   # seconds

# UART command nibbles (lower 4 bits of the byte)
CMD_ENROLL       = 0x1
CMD_FACE_DETECT  = 0x2

# ── Simulation flag ──────────────────────────────────────────
# Set True  → UART is stubbed; FPGA PIN challenge is emulated in software.
# Set False → Real UART is opened; simulate_fpga() is NOT called (FPGA handles PIN).
# Future integration: flip this to False and connect the FPGA.
SIMULATION_MODE  = True


# ════════════════════════════════════════════════════════════
#  CAMERA HELPERS
# ════════════════════════════════════════════════════════════

class PiCameraCapture:
    """Thin wrapper around Picamera2 that mimics the cv2.VideoCapture API."""

    def __init__(self, width=CAPTURE_WIDTH, height=CAPTURE_HEIGHT):
        self._cam = Picamera2()
        cfg = self._cam.create_preview_configuration(
            main={"format": "RGB888", "size": (width, height)}
        )
        self._cam.configure(cfg)
        self._cam.start()
        time.sleep(0.5)          # allow AEC/AWB to settle

    def read(self):
        """Return (True, BGR_frame) – same contract as cv2.VideoCapture.read()."""
        frame_rgb = self._cam.capture_array()
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        return True, frame_bgr

    def release(self):
        self._cam.stop()
        self._cam.close()

    def isOpened(self):
        return True


def open_camera():
    """Open the appropriate camera object depending on available libraries."""
    if PICAMERA2_AVAILABLE:
        print("[INFO] Using Picamera2 (Pi Camera Module)")
        return PiCameraCapture()
    else:
        print("[INFO] Using cv2.VideoCapture(0) (fallback / USB webcam)")
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAPTURE_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
        return cap


# ════════════════════════════════════════════════════════════
#  UART HELPER
# ════════════════════════════════════════════════════════════

def open_uart():
    """
    Open the hardware UART port, or return None in simulation mode.

    Future integration: set SIMULATION_MODE = False at the top of this file.
    The rest of the code requires zero changes — uart_send_byte() and
    simulate_fpga() already branch on (ser is None) / SIMULATION_MODE.
    """
    if SIMULATION_MODE:
        print("[SIMULATION] UART disabled – running in software simulation mode.")
        return None

    try:
        ser = serial.Serial(UART_PORT, UART_BAUD, timeout=UART_TIMEOUT)
        print(f"[UART] Opened {UART_PORT} @ {UART_BAUD} baud")
        return ser
    except serial.SerialException as e:
        print(f"[UART] Cannot open {UART_PORT}: {e}")
        print("[UART] Falling back to simulation (ser = None).")
        return None


def uart_send_byte(ser, byte_val, label: str = ""):
    """
    Send one byte over UART, or print a structured simulation trace.

    Parameters
    ----------
    ser       : serial.Serial | None
    byte_val  : int   – the byte to transmit (only low 8 bits used)
    label     : str   – optional human-readable description for simulation log
    """
    if ser is None:
        tag = f"  ({label})" if label else ""
        print(f"[SIMULATION] Sent byte: 0x{byte_val:02X}{tag}")
        return
    ser.write(bytes([byte_val & 0xFF]))
    print(f"[UART] Sent: 0x{byte_val:02X}")


def build_uart_byte(user_id: int, command: int) -> int:
    """
    Pack USER_ID into bits [7:4] and command into bits [3:0].
    user_id : 0-15  (4 bits)
    command : 0-15  (4 bits)
    """
    return ((user_id & 0x0F) << 4) | (command & 0x0F)


# ════════════════════════════════════════════════════════════
#  USER DATABASE  (JSON)
# ════════════════════════════════════════════════════════════

def load_users() -> dict:
    if os.path.exists(USERS_JSON):
        with open(USERS_JSON, "r") as f:
            raw = json.load(f)
        # JSON keys are always strings; convert to int for our use
        return {int(k): v for k, v in raw.items()}
    return {}


def save_users(users: dict):
    with open(USERS_JSON, "w") as f:
        json.dump(users, f, indent=2)


def next_user_id(users: dict) -> int:
    return max(users.keys(), default=-1) + 1


def find_user_by_name(users: dict, name: str):
    """Return (user_id, info) or (None, None)."""
    for uid, info in users.items():
        if info["name"].lower() == name.lower():
            return uid, info
    return None, None


# ════════════════════════════════════════════════════════════
#  HAAR CASCADE  (shared detector instance)
# ════════════════════════════════════════════════════════════

def load_cascade():
    detector = cv2.CascadeClassifier(CASCADE_PATH)
    if detector.empty():
        print(f"[ERROR] Haar Cascade not found at: {CASCADE_PATH}")
        sys.exit(1)
    return detector


def detect_face(detector, gray_frame):
    """
    Detect faces in a grayscale frame.
    Returns list of (x, y, w, h) rectangles.
    """
    faces = detector.detectMultiScale(
        gray_frame,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(60, 60),          # ignore tiny blobs
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    return faces if len(faces) > 0 else []


# ════════════════════════════════════════════════════════════
#  MODE 1 – ENROLL
# ════════════════════════════════════════════════════════════

def enroll_user():
    print("\n═══════════════════════════════")
    print("       ENROLL NEW USER         ")
    print("═══════════════════════════════")

    # ── Collect user details ──────────────────────────────────
    name = input("Enter user name: ").strip()
    if not name:
        print("[ERROR] Name cannot be empty.")
        return

    pin = ""
    while len(pin) != 4 or not pin.isdigit():
        pin = input("Enter 4-digit PIN: ").strip()
        if len(pin) != 4 or not pin.isdigit():
            print("[ERROR] PIN must be exactly 4 digits (0-9).")

    # ── Assign ID and persist ─────────────────────────────────
    users = load_users()
    user_id = next_user_id(users)
    users[user_id] = {"name": name, "pin": pin}
    save_users(users)

    user_dir = os.path.join(DATASET_DIR, str(user_id))
    os.makedirs(user_dir, exist_ok=True)

    print(f"\n[INFO] Assigned USER_ID = {user_id}")
    print(f"[INFO] Saving face images to: {user_dir}")
    print(f"[INFO] Target sample count  : {ENROLL_SAMPLES}")

    # ── Open camera and Haar detector ────────────────────────
    detector = load_cascade()
    cap = open_camera()

    sample_count = 0
    print("\n[INFO] Look at the camera. Press 'q' to abort.")

    while sample_count < ENROLL_SAMPLES:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Camera read failed.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Equalise histogram → better detection in varied lighting
        gray = cv2.equalizeHist(gray)
        faces = detect_face(detector, gray)

        display = frame.copy()

        for (x, y, w, h) in faces:
            # Crop, resize, and save
            face_roi = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_roi, FACE_SIZE)
            img_path = os.path.join(user_dir, f"{sample_count:04d}.jpg")
            cv2.imwrite(img_path, face_resized)
            sample_count += 1

            # Visual feedback
            cv2.rectangle(display, (x, y), (x+w, y+h), (0, 220, 0), 2)
            cv2.putText(display, f"Samples: {sample_count}/{ENROLL_SAMPLES}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            break  # process only the first (largest) face per frame

        cv2.imshow("Enroll – press q to abort", display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[INFO] Enroll aborted by user.")
            break

        time.sleep(0.05)   # ~20 fps – keeps CPU load low

    cap.release()
    cv2.destroyAllWindows()

    if sample_count >= ENROLL_SAMPLES:
        print(f"\n[SUCCESS] Enrolled '{name}' (ID={user_id}) with {sample_count} samples.")
    else:
        print(f"[WARN] Only {sample_count} samples captured for '{name}'.")

    # ── UART: send ENROLL command + PIN to FPGA ───────────────
    ser = open_uart()
    byte_val = build_uart_byte(user_id, CMD_ENROLL)
    print(f"\n[INFO] Sending ENROLL sequence for '{name}' (ID={user_id})")
    uart_send_byte(ser, byte_val,
                   label=f"USER_ID={user_id} | CMD=ENROLL")
    uart_send_byte(ser, user_id & 0xFF,
                   label=f"USER_ID raw = {user_id}")

    # Send each PIN digit separately
    for i, digit in enumerate(pin):
        uart_send_byte(ser, int(digit), label=f"PIN digit {i}: {digit}")
        time.sleep(0.02)   # small inter-byte gap for FPGA UART RX FIFO

    if ser:
        ser.close()

    print("[INFO] Enroll + UART sequence complete.\n")


# ════════════════════════════════════════════════════════════
#  MODE 2 – TRAIN
# ════════════════════════════════════════════════════════════

def train_model():
    print("\n═══════════════════════════════")
    print("        TRAIN MODEL            ")
    print("═══════════════════════════════")

    if not os.path.exists(DATASET_DIR):
        print(f"[ERROR] Dataset directory '{DATASET_DIR}' not found. Enroll users first.")
        return

    faces_data  = []   # list of 2-D numpy arrays
    labels_data = []   # list of integer label IDs
    label_map   = {}   # label_id (int) → name (str)

    users = load_users()

    for user_id_str in sorted(os.listdir(DATASET_DIR)):
        user_path = os.path.join(DATASET_DIR, user_id_str)
        if not os.path.isdir(user_path):
            continue

        try:
            uid = int(user_id_str)
        except ValueError:
            continue

        name = users.get(uid, {}).get("name", f"user_{uid}")
        label_map[uid] = name
        img_count = 0

        for img_file in os.listdir(user_path):
            if not img_file.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img_path = os.path.join(user_path, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, FACE_SIZE)
            faces_data.append(img)
            labels_data.append(uid)
            img_count += 1

        print(f"  [INFO] User '{name}' (ID={uid}): {img_count} images loaded")

    if len(faces_data) == 0:
        print("[ERROR] No face images found in dataset.")
        return

    print(f"\n[INFO] Total training samples: {len(faces_data)}")
    print("[INFO] Training LBPH model …")

    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=1,
        neighbors=8,
        grid_x=8,
        grid_y=8
    )
    recognizer.train(faces_data, np.array(labels_data, dtype=np.int32))
    recognizer.save(MODEL_FILE)

    np.save(LABELS_FILE, label_map)

    print(f"[SUCCESS] Model saved  → {MODEL_FILE}")
    print(f"[SUCCESS] Labels saved → {LABELS_FILE}")
    print(f"[INFO]    Label map    : {label_map}\n")


# ════════════════════════════════════════════════════════════
#  FPGA SIMULATION  (replace with real UART logic later)
# ════════════════════════════════════════════════════════════

def simulate_fpga(user_id: int, users: dict) -> bool:
    """
    Emulate the PIN-verification logic that will run on the FPGA.

    In the real system this function is NOT called — the FPGA receives
    USER_ID over UART, prompts its own keypad, and sends back an ACK/NAK.
    Here we replicate that interaction on the console so the full
    authentication pipeline can be tested without hardware.

    Returns True if PIN is correct, False otherwise.
    """
    print("\n" + "─" * 42)
    print("[SIMULATION] FPGA PIN Challenge Initiated")
    print(f"[SIMULATION] Received USER_ID: {user_id}")
    print("[SIMULATION] Waiting for PIN input (simulating keypad)…")

    stored_info = users.get(user_id)
    if stored_info is None:
        # Should never happen if called after a successful recognition,
        # but guard defensively.
        print(f"[SIMULATION] ERROR: USER_ID {user_id} not found in database.")
        print("─" * 42)
        return False

    MAX_ATTEMPTS = 3
    for attempt in range(1, MAX_ATTEMPTS + 1):
        entered = input(f"[SIMULATION] Enter PIN (attempt {attempt}/{MAX_ATTEMPTS}): ").strip()

        if len(entered) != 4 or not entered.isdigit():
            print("[SIMULATION] Invalid format — PIN must be 4 digits.")
            continue

        if entered == stored_info["pin"]:
            print("─" * 42)
            print("  ✔  ACCESS GRANTED")
            print("─" * 42 + "\n")
            return True
        else:
            remaining = MAX_ATTEMPTS - attempt
            if remaining > 0:
                print(f"[SIMULATION] Incorrect PIN. {remaining} attempt(s) remaining.")
            else:
                print("[SIMULATION] Incorrect PIN. No attempts remaining.")

    print("─" * 42)
    print("  ✘  ACCESS DENIED")
    print("─" * 42 + "\n")
    return False


# ════════════════════════════════════════════════════════════
#  MODE 3 – RECOGNIZE + UART
# ════════════════════════════════════════════════════════════

def recognize_and_authenticate():
    print("\n═══════════════════════════════")
    print("   RECOGNIZE + UART AUTH       ")
    print("═══════════════════════════════")

    # ── Load model ───────────────────────────────────────────
    if not os.path.exists(MODEL_FILE):
        print(f"[ERROR] Trained model '{MODEL_FILE}' not found. Run Train first.")
        return
    if not os.path.exists(LABELS_FILE):
        print(f"[ERROR] Labels file '{LABELS_FILE}' not found. Run Train first.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_FILE)

    label_map = np.load(LABELS_FILE, allow_pickle=True).item()
    users     = load_users()

    print(f"[INFO] Model loaded. Known users: {label_map}")

    detector  = load_cascade()
    cap       = open_camera()
    ser       = open_uart()

    # Track recently authenticated users to avoid spamming UART
    last_sent  = {}     # user_id → timestamp of last UART send
    SEND_COOLDOWN = 5   # seconds between repeat sends for same user

    print("\n[INFO] Starting live recognition. Press 'q' to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Camera read failed.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = detect_face(detector, gray)

        display = frame.copy()

        for (x, y, w, h) in faces:
            face_roi     = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_roi, FACE_SIZE)

            label_id, confidence = recognizer.predict(face_resized)

            # ── LBPH confidence: 0 = perfect, >100 = no match ──
            if confidence < CONFIDENCE_THRESH:
                name    = label_map.get(label_id, "Unknown")
                user_id = label_id
                status  = f"{name}  [{confidence:.1f}]"
                color   = (0, 220, 0)   # green = recognised

                # ── UART + optional FPGA simulation ───────────
                now = time.time()
                if now - last_sent.get(user_id, 0) >= SEND_COOLDOWN:
                    byte_val = build_uart_byte(user_id, CMD_FACE_DETECT)

                    print(f"\n[INFO] Face recognised: {name} (ID={user_id})  "
                          f"confidence={confidence:.1f}")
                    print(f"[SIMULATION] Sending USER_ID → FPGA")

                    uart_send_byte(ser, byte_val,
                                   label=f"USER_ID={user_id} | CMD=FACE_DETECTED")
                    uart_send_byte(ser, user_id & 0xFF,
                                   label=f"USER_ID raw = {user_id}")

                    last_sent[user_id] = now   # stamp BEFORE blocking on PIN input

                    # ── FPGA simulation: PIN challenge ─────────
                    # In production (SIMULATION_MODE=False) this block is
                    # skipped entirely; the FPGA handles PIN verification.
                    if SIMULATION_MODE:
                        # Pause the camera loop while user types PIN.
                        # The window freezes briefly — acceptable for simulation.
                        cv2.destroyAllWindows()
                        simulate_fpga(user_id, users)
                        cv2.namedWindow("Recognition")

            else:
                status = f"Unknown  [{confidence:.1f}]"
                color  = (0, 0, 220)   # red = unknown

            # Draw bounding box and label
            cv2.rectangle(display, (x, y), (x+w, y+h), color, 2)
            cv2.putText(display, status, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            break  # only process the most prominent face

        if len(faces) == 0:
            cv2.putText(display, "No face detected", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 255), 2)

        cv2.putText(display, "Press 'q' to quit", (10, CAPTURE_HEIGHT - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        cv2.imshow("Recognition", display)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # No explicit sleep – waitKey(1) provides ~1 ms yield

    cap.release()
    cv2.destroyAllWindows()
    if ser:
        ser.close()
    print("[INFO] Recognition session ended.\n")


# ════════════════════════════════════════════════════════════
#  MENU
# ════════════════════════════════════════════════════════════

def print_menu():
    print("\n╔══════════════════════════════════════╗")
    print("║  Pi Face Recognition + FPGA Auth     ║")
    print("╠══════════════════════════════════════╣")
    print("║  1  →  Enroll user                   ║")
    print("║  2  →  Train model                   ║")
    print("║  3  →  Recognize + UART auth          ║")
    print("║  0  →  Exit                           ║")
    print("╚══════════════════════════════════════╝")


def main():
    os.makedirs(DATASET_DIR, exist_ok=True)

    while True:
        print_menu()
        choice = input("Select option: ").strip()

        if choice == "1":
            enroll_user()
        elif choice == "2":
            train_model()
        elif choice == "3":
            recognize_and_authenticate()
        elif choice == "0":
            print("[INFO] Exiting. Goodbye!")
            break
        else:
            print("[WARN] Invalid choice. Enter 1, 2, 3, or 0.")


if __name__ == "__main__":
    main()