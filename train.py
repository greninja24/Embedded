"""
train.py — Build a face embedding database using DeepFace (FaceNet-512).

Instead of training a model, DeepFace extracts a 512-dim embedding vector
per face. We store one *averaged* embedding per person.

At recognition time we compute cosine similarity — far more robust than LBPH.

Requirements:
    pip install deepface tf-keras opencv-python-headless
"""

import os
import json
import numpy as np
from deepface import DeepFace

# ─── CONFIG ────────────────────────────────────────────────────────────────────
DATASET_DIR  = "dataset"
MODEL_NAME   = "Facenet512"     # Options: Facenet, Facenet512, ArcFace, VGG-Face
OUTPUT_FILE  = "embeddings.json"
# ───────────────────────────────────────────────────────────────────────────────


def get_embedding(img_path: str) -> np.ndarray | None:
    """Return 512-dim embedding or None on failure."""
    try:
        result = DeepFace.represent(
            img_path    = img_path,
            model_name  = MODEL_NAME,
            enforce_detection = False,   # don't crash on bad frames
            detector_backend  = "opencv"
        )
        return np.array(result[0]["embedding"])
    except Exception as e:
        print(f"  [SKIP] {img_path}: {e}")
        return None


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


# ── Main ───────────────────────────────────────────────────────────────────────
embeddings_db: dict[str, list[float]] = {}

people = [p for p in sorted(os.listdir(DATASET_DIR))
          if os.path.isdir(os.path.join(DATASET_DIR, p))]

if not people:
    print("[ERROR] No person folders found in", DATASET_DIR)
    exit()

for person in people:
    person_dir = os.path.join(DATASET_DIR, person)
    images = [f for f in os.listdir(person_dir)
              if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    print(f"[{person}] Processing {len(images)} images …")

    vecs = []
    for img_name in images:
        vec = get_embedding(os.path.join(person_dir, img_name))
        if vec is not None:
            vecs.append(vec)

    if not vecs:
        print(f"  [WARN] No valid embeddings for {person}, skipping.")
        continue

    # Average embedding = robust, compact representation
    mean_vec = np.mean(vecs, axis=0)
    mean_vec = mean_vec / np.linalg.norm(mean_vec)   # L2-normalise

    embeddings_db[person] = mean_vec.tolist()
    print(f"  → {len(vecs)} embeddings averaged → stored for '{person}'")

with open(OUTPUT_FILE, "w") as f:
    json.dump(embeddings_db, f)

print(f"\n[DONE] Embeddings saved to '{OUTPUT_FILE}'")
print(f"       People enrolled: {list(embeddings_db.keys())}")
