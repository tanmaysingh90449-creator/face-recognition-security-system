"""Step 2: Train the LBPH face recognizer from the captured dataset.

Usage:
    python src/train_model.py

Reads dataset/<name>/*.jpg, trains cv2.face.LBPHFaceRecognizer, and saves
model/trainer.yml plus model/labels.txt (one "id,name" line per person).
"""

import os
import sys

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "model")
FACE_SIZE = (200, 200)


def load_dataset():
    if not os.path.isdir(DATASET_DIR):
        sys.exit("No dataset/ folder found. Run capture_dataset.py first.")

    faces, labels, label_names = [], [], {}
    people = sorted(
        d for d in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, d))
    )
    if not people:
        sys.exit("dataset/ is empty. Run capture_dataset.py first.")

    for label_id, name in enumerate(people):
        label_names[label_id] = name
        person_dir = os.path.join(DATASET_DIR, name)
        count = 0
        for filename in sorted(os.listdir(person_dir)):
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            image = cv2.imread(os.path.join(person_dir, filename), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            faces.append(cv2.resize(image, FACE_SIZE))
            labels.append(label_id)
            count += 1
        print(f"{name}: {count} samples")

    if not faces:
        sys.exit("No usable face images found in dataset/.")
    return faces, np.array(labels), label_names


def train() -> None:
    faces, labels, label_names = load_dataset()

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, labels)

    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, "trainer.yml")
    recognizer.write(model_path)

    labels_path = os.path.join(MODEL_DIR, "labels.txt")
    with open(labels_path, "w", encoding="utf-8") as f:
        for label_id, name in sorted(label_names.items()):
            f.write(f"{label_id},{name}\n")

    print(f"Trained on {len(faces)} samples, {len(label_names)} person(s).")
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    train()
