# Face Recognition Security System

A small, working face-recognition security system built with Python and
OpenCV. It captures a face dataset from a webcam, trains an LBPH
(Local Binary Patterns Histograms) recognizer, and then identifies known
faces in real time. Unknown faces are logged as security alerts with a
timestamp and a saved snapshot.

> Note: This is a learning/portfolio project. LBPH is a classic
> computer-vision method — good for a single-camera demo with a small
> number of enrolled people, not a replacement for production-grade
> biometric security.

## Features

- **Dataset capture** — saves cropped grayscale face samples for a named
  person from the webcam.
- **Training** — trains an OpenCV LBPH recognizer and stores the model
  plus a label map.
- **Real-time recognition** — draws a box and name for known faces;
  unknown faces are marked `Unknown`.
- **Unknown-face alerts** — every unknown detection (throttled) is
  appended to `alerts/alerts.log` and a snapshot is saved in `alerts/`.

## Tech Stack

- Python 3
- OpenCV (`opencv-contrib-python`, needed for LBPH) + Haar cascade face
  detection
- NumPy

## Project Structure

```
face-recognition-security-system/
├── requirements.txt
├── src/
│   ├── capture_dataset.py   # Step 1: collect face samples
│   ├── train_model.py       # Step 2: train the LBPH recognizer
│   └── recognize.py         # Step 3: live recognition + alerts
├── dataset/                 # created automatically (face samples)
├── model/                   # created automatically (trained model)
└── alerts/                  # created automatically (unknown-face log)
```

## How to Run

```bash
cd face-recognition-security-system
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 1. Capture samples for each person (look at the camera, move slightly)
python src/capture_dataset.py --name Tanmay --samples 50

# 2. Train the recognizer
python src/train_model.py

# 3. Start live recognition (press Q to quit)
python src/recognize.py
```

## How It Works

1. The Haar cascade (`haarcascade_frontalface_default.xml`, bundled with
   OpenCV) locates faces in each webcam frame.
2. Cropped, grayscale, resized face images are stored per person.
3. `cv2.face.LBPHFaceRecognizer` learns texture patterns for each person.
4. During recognition, a match is accepted only if the LBPH confidence
   (distance — lower is better) is below a threshold; otherwise the face
   is treated as unknown and an alert is logged.

## Author

**Tanmay Singh** — Trainee Engineer, Software Development @ BEL
[LinkedIn](https://www.linkedin.com/in/tanmay-singh-b7819625a)
