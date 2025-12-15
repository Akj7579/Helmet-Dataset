# -*- coding: utf-8 -*-
"""
Helmet Detection – Real-Time Video (Webcam)
Author: abin.k
"""

# --------------------------------------------------
# IMPORTS
# --------------------------------------------------
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model

import numpy as np
import cv2
import os
import time

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
BASE_DIR = r"D:\OneDrive - JK Paper Limited\Personal\AI Course\Deep Learning\Helmet_Dataset"
MODEL_PATH = os.path.join(BASE_DIR, "helmet_classifier.h5")

CLASS_NAMES = [
    "Person With Helmet",
    "Person Without Helmet",
    "No Person Detected"
]

COLORS = {
    "Person With Helmet": (0, 255, 0),      # Green
    "Person Without Helmet": (0, 0, 255),   # Red
    "No Person Detected": (255, 255, 0)     # Yellow
}

CONFIDENCE_THRESHOLD = 0.50

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------
print("[INFO] loading helmet classifier...")
model = load_model(MODEL_PATH)

# --------------------------------------------------
# START VIDEO STREAM (WINDOWS SAFE)
# --------------------------------------------------
print("[INFO] starting webcam...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
time.sleep(2.0)

# --------------------------------------------------
# FPS CALCULATION
# --------------------------------------------------
prev_time = 0

# --------------------------------------------------
# VIDEO LOOP
# --------------------------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Failed to read frame from webcam")
        break

    # Resize only for model input
    frame_resized = cv2.resize(frame, (224, 224))

    # Preprocess
    img = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
    img = img_to_array(img)
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)

    # Prediction
    preds = model.predict(img, verbose=0)[0]
    class_id = np.argmax(preds)
    confidence = preds[class_id]

    if confidence < CONFIDENCE_THRESHOLD:
        label = "Low Confidence"
        color = (200, 200, 200)
    else:
        label = CLASS_NAMES[class_id]
        color = COLORS[label]

    label_text = f"{label} : {confidence * 100:.2f}%"

    # --------------------------------------------------
    # DRAW TEXT WITH BACKGROUND (VISIBLE ALWAYS)
    # --------------------------------------------------
    (tw, th), _ = cv2.getTextSize(
        label_text,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        2
    )

    cv2.rectangle(
        frame,
        (10, 10),
        (20 + tw, 20 + th),
        color,
        -1
    )

    cv2.putText(
        frame,
        label_text,
        (15, 15 + th),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 0),
        2
    )

    # --------------------------------------------------
    # FPS DISPLAY
    # --------------------------------------------------
    curr_time = time.time()
    fps = int(1 / (curr_time - prev_time)) if prev_time != 0 else 0
    prev_time = curr_time

    cv2.putText(
        frame,
        f"FPS: {fps}",
        (10, frame.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    # --------------------------------------------------
    # SHOW OUTPUT
    # --------------------------------------------------
    cv2.imshow("Helmet Detection - Live", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# --------------------------------------------------
# CLEANUP
# --------------------------------------------------
cap.release()
cv2.destroyAllWindows()
