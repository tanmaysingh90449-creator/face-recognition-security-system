"""Step 3: Real-time face recognition with unknown-face alert logging.

Usage:
    python src/recognize.py

Known faces are labelled with their name. Unknown faces are marked
"Unknown", and an alert (timestamp + snapshot) is written to alerts/,
throttled so the log is not flooded. Press Q to quit.
"""

import os
import sys
import time
from datetime import datetime

import cv2

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "trainer.yml")
LABELS_PATH = os.path.join(BASE_DIR, "model", "labels.txt")
ALERTS_DIR = os.path.join(BASE_DIR, "alerts")
FACE_SIZE = (200, 200)
# LBPH confidence is a distance: lower = better match.
CONFIDENCE_THRESHOLD = 70
ALERT_INTERVAL_SECONDS = 10


def load_labels() -> dict:
    labels = {}
    with open(LABELS_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            label_id, name = line.split(",", 1)
            labels[int(label_id)] = name
    return labels


def log_alert(frame) -> None:
    os.makedirs(ALERTS_DIR, exist_ok=True)
    now = datetime.now()
    snapshot = os.path.join(ALERTS_DIR, now.strftime("unknown_%Y%m%d_%H%M%S.jpg"))
    cv2.imwrite(snapshot, frame)
    log_path = os.path.join(ALERTS_DIR, "alerts.log")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(
            f"{now.isoformat(timespec='seconds')} UNKNOWN FACE detected, "
            f"snapshot: {os.path.basename(snapshot)}\n"
        )
    print(f"[ALERT] Unknown face at {now:%H:%M:%S} -> {snapshot}")


def recognize() -> None:
    if not os.path.isfile(MODEL_PATH) or not os.path.isfile(LABELS_PATH):
        sys.exit("Model not found. Run capture_dataset.py and train_model.py first.")

    labels = load_labels()
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)

    cascade_path = os.path.join(
        cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
    )
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        sys.exit(f"Could not load Haar cascade from {cascade_path}")

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        sys.exit("Could not open webcam (index 0).")

    last_alert = 0.0
    print("Recognition running. Press Q to quit.")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Failed to read frame from webcam.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

            for x, y, w, h in faces:
                face = cv2.resize(gray[y : y + h, x : x + w], FACE_SIZE)
                label_id, confidence = recognizer.predict(face)

                if confidence < CONFIDENCE_THRESHOLD:
                    name = labels.get(label_id, "Unknown")
                    colour = (0, 200, 0)
                    text = f"{name} ({confidence:.0f})"
                else:
                    colour = (0, 0, 255)
                    text = "Unknown"
                    if time.time() - last_alert >= ALERT_INTERVAL_SECONDS:
                        log_alert(frame)
                        last_alert = time.time()

                cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
                cv2.putText(
                    frame,
                    text,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    colour,
                    2,
                )

            cv2.imshow("Face Recognition Security (Q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    recognize()
