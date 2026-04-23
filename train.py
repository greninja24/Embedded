import cv2
import os
import json
import numpy as np

DATASET_DIR = "dataset"
MODEL_PATH  = "trainer.yml"
LABELS_PATH = "labels.json"
FACE_SIZE   = (100, 100)


def augment(img):
    """Return original + a few augmented variants to pad dataset diversity."""
    variants = [img]
    # Horizontal flip
    variants.append(cv2.flip(img, 1))
    # Slight brightness shift
    brighter = np.clip(img.astype(np.int16) + 20, 0, 255).astype(np.uint8)
    darker   = np.clip(img.astype(np.int16) - 20, 0, 255).astype(np.uint8)
    variants += [brighter, darker]
    return variants


def load_dataset(dataset_dir, use_augmentation=True):
    faces, labels = [], []
    label_map     = {}
    label_id      = 0

    for person_name in sorted(os.listdir(dataset_dir)):
        person_path = os.path.join(dataset_dir, person_name)
        if not os.path.isdir(person_path):
            continue

        label_map[label_id] = person_name
        img_count = 0

        for fname in os.listdir(person_path):
            if not fname.lower().endswith((".jpg", ".png")):
                continue
            img_path = os.path.join(person_path, fname)
            img      = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, FACE_SIZE)

            if use_augmentation:
                for variant in augment(img):
                    faces.append(variant)
                    labels.append(label_id)
                    img_count += 1
            else:
                faces.append(img)
                labels.append(label_id)
                img_count += 1

        print(f"  {person_name}: {img_count} samples (label {label_id})")
        label_id += 1

    return faces, np.array(labels), label_map


def main():
    print("Loading dataset...")
    faces, labels, label_map = load_dataset(DATASET_DIR)

    if len(faces) == 0:
        print("No images found in dataset/. Run face_detection.py first.")
        return

    print(f"\nTraining LBPH on {len(faces)} samples across {len(label_map)} people...")

    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=2,       # 2 captures more texture detail than default 1
        neighbors=16,   # more discriminative than default 8
        grid_x=8,
        grid_y=8
    )
    recognizer.train(faces, labels)
    recognizer.save(MODEL_PATH)

    with open(LABELS_PATH, "w") as f:
        json.dump({str(k): v for k, v in label_map.items()}, f, indent=2)

    print(f"\nModel saved → {MODEL_PATH}")
    print(f"Labels saved → {LABELS_PATH}")
    print("\nLabel map:")
    for k, v in label_map.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()