# -*- coding: utf-8 -*-
"""
Helmet Classification – Image Folder Inference
Author: abin.k
"""

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model
import numpy as np
import cv2
import os

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
BASE_DIR = r"D:\OneDrive - JK Paper Limited\Personal\AI Course\Deep Learning\Helmet_Dataset"
IMAGE_DIR = os.path.join(BASE_DIR, "Testing")
MODEL_PATH = os.path.join(BASE_DIR, "helmet_classifier.h5")

# Class names MUST match training folder order
CLASS_NAMES = [
    "Person With Helmet",
    "Person Without Helmet",
    "No Person Detected"
]

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------
print("[INFO] loading helmet classifier...")
model = load_model(MODEL_PATH)

# --------------------------------------------------
# PROCESS IMAGES
# --------------------------------------------------
for file_name in os.listdir(IMAGE_DIR):

    image_path = os.path.join(IMAGE_DIR, file_name)
    image = cv2.imread(image_path)

    if image is None:
        print(f"[WARNING] Cannot read image: {file_name}")
        continue

    print(f"[INFO] processing: {file_name}")

    # Preprocess full image
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_resized = cv2.resize(image_rgb, (224, 224))
    image_array = img_to_array(image_resized)
    image_array = preprocess_input(image_array)
    image_array = np.expand_dims(image_array, axis=0)

    # Predict
    preds = model.predict(image_array, verbose=0)[0]

    class_id = np.argmax(preds)
    confidence = preds[class_id] * 100

    label = f"{CLASS_NAMES[class_id]}: {confidence:.2f}%"

    # Display result
    cv2.putText(
        image, label, (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3
    )

    cv2.imshow("Helmet Detection Output", image)
    cv2.waitKey(0)

cv2.destroyAllWindows()
