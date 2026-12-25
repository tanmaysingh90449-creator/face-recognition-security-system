"""Step 1: Capture a face dataset for one person from the webcam.

Usage:
    python src/capture_dataset.py --name Tanmay --samples 50

Cropped grayscale face images are saved to dataset/<name>/.
Press Q to stop early.
"""

import argparse
import os
import sys

import cv2

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
FACE_SIZE = (200, 200)


def load_face_cascade() -> cv2.CascadeClassifier:
    cascade_path = os.path.join(
        cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
    )
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        sys.exit(f"Could not load Haar cascade from {cascade_path}")
    return cascade


def capture(name: str, samples: int) -> None:
    person_dir = os.path.join(DATASET_DIR, name)
    os.makedirs(person_dir, exist_ok=True)

    cascade = load_face_cascade()
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        sys.exit("Could not open webcam (index 0).")

    saved = 0
    print(f"Capturing {samples} samples for '{name}'. Press Q to stop.")
    try:
        while saved < samples:
            ok, frame = camera.read()
            if not ok:
                print("Failed to read frame from webcam.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

            for x, y, w, h in faces:
                face = cv2.resize(gray[y : y + h, x : x + w], FACE_SIZE)
                saved += 1
                path = os.path.join(person_dir, f"{saved:03d}.jpg")
                cv2.imwrite(path, face)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
                cv2.putText(
                    frame,
                    f"{name}: {saved}/{samples}",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 200, 0),
                    2,
                )
                break  # one sample per frame keeps the dataset varied

            cv2.imshow("Capture dataset (Q to quit)", frame)
            if cv2.waitKey(100) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"Saved {saved} samples to {person_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="Person's name, e.g. Tanmay")
    parser.add_argument("--samples", type=int, default=50, help="Number of samples")
    args = parser.parse_args()
    capture(args.name, args.samples)
