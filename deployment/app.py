import cv2
import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from collections import deque, Counter

def resource_path(relative_path):
    """ Get absolute path to resource, works for dev and for PyInstaller """
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")

    return os.path.join(base_path, relative_path)

MODEL_PATH = resource_path('face_model.h5')
LABELS_PATH = resource_path('labels.txt')
IMG_SIZE = 160
SMOOTHING_FRAMES = 10         

model = tf.keras.models.load_model(MODEL_PATH)
with open(LABELS_PATH, 'r') as f:
    class_names = [line.strip() for line in f.readlines()]

CASCADE_PATH = resource_path('haarcascade_frontalface_default.xml')
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

if face_cascade.empty():
    print(f"Error: Could not load cascade from {CASCADE_PATH}")
prediction_history = deque(maxlen=SMOOTHING_FRAMES)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def nothing(x):
    pass

cv2.namedWindow('Face Detection')
cv2.createTrackbar('Threshold %', 'Face Detection', 35, 100, nothing)

cap = cv2.VideoCapture(0)

try:
    while True:
        ret, frame = cap.read()
        if not ret: break

        # --- NEW: Check if the window was closed via the "X" button ---
        # This property returns -1 if the window is closed
        if cv2.getWindowProperty('Face Detection', cv2.WND_PROP_VISIBLE) < 1:
            break

        # Get the current value from the trackbar
        current_threshold = cv2.getTrackbarPos('Threshold %', 'Face Detection') / 100.0

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            roi = frame[y:y+h, x:x+w]

            # Low-light enhancement
            lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l_enhanced = clahe.apply(l)
            roi_enhanced = cv2.cvtColor(cv2.merge((l_enhanced, a, b)), cv2.COLOR_LAB2BGR)

            # Preprocess & Predict
            roi_resized = cv2.resize(roi_enhanced, (IMG_SIZE, IMG_SIZE))
            roi_preprocessed = preprocess_input(np.array(roi_resized, dtype=np.float32))
            roi_batch = np.expand_dims(roi_preprocessed, axis=0)

            preds = model.predict(roi_batch, verbose=0)
            idx = np.argmax(preds[0])
            conf = preds[0][idx]

            # Logic using the Slider value
            if conf > current_threshold:
                prediction_history.append("Person")
            else:
                prediction_history.append("Unknown")

            most_common = Counter(prediction_history).most_common(1)[0][0]

            if most_common == "Person":
                color = (0, 255, 0)
                label_text = f"Person ({conf*100:.1f}%)"
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, label_text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # UI Feedback: Show the current threshold setting on the frame
        cv2.putText(frame, f"Min Conf: {int(current_threshold*100)}%", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow('Face Detection', frame)

        key = cv2.waitKey(1)
        if key == 27: # Esc key
            break
finally:
    print("Cleaning up...")
    cap.release()
    cv2.destroyAllWindows()