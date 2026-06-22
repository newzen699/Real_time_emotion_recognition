# Real-Time Emotion Recognition

A Python-based project that detects human emotions in real time through a webcam feed using OpenCV and a trained Convolutional Neural Network (CNN). Built during my third year of Computer Science Engineering as part of exploring computer vision and deep learning applications.

---

## What It Does

The system captures live video from a webcam, detects faces using Haar Cascade classifiers, and classifies the facial expression into one of seven emotions:

- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

The predicted emotion label is displayed directly on the video feed in real time.

---

## How It Works

1. The webcam feed is captured using OpenCV
2. Faces are detected in each frame using Haar Cascade (`haarcascade_frontalface_default.xml`)
3. The detected face is cropped, resized to 48x48 pixels, and normalised
4. The preprocessed image is passed to a pre-trained CNN model (saved as `.json` + `.h5`)
5. The model outputs a prediction across 7 emotion classes
6. The emotion label is overlaid on the video frame using `cv2.putText`

---

## Project Structure

```
Real_time_emotion_recognition/
│
├── images/               # Sample output images
├── Trained.ipynb         # Notebook used for model training
├── Untitled1.ipynb       # Exploratory notebook
├── detect.py             # Face detection logic
├── logic.py              # Core prediction logic
├── main.py               # Entry point
├── realtime.py           # Real-time webcam inference
└── .gitignore
```

> Note: The trained model files (`Trainedmodel.json` and `Trainedmodel.h5`) are not included in this repo due to file size. You can train your own using `Trained.ipynb` or use a compatible FER dataset model.

---

## Tech Stack

- **Python**
- **OpenCV** — face detection and webcam handling
- **Keras / TensorFlow** — loading and running the CNN model
- **NumPy** — image preprocessing

---

## Requirements

```
opencv-python
keras
tensorflow
numpy
```

Install with:

```bash
pip install opencv-python keras tensorflow numpy
```

---

## Running the Project

```bash
python realtime.py
```

Make sure your webcam is connected and the model files (`Trainedmodel.json`, `Trainedmodel.h5`) are in the same directory.

---

## Built With

This project was developed as part of my academic coursework at Chandigarh University (Aug–Nov 2023) to explore the practical applications of real-time computer vision and deep learning.
