# -*- coding: utf-8 -*-
"""
Created on Sat Dec 13 21:52:13 2025

@author: abin.k
"""

from tensorflow.keras.preprocessing.image import ImageDataGenerator,load_img,img_to_array 
from tensorflow.keras.layers import AveragePooling2D,Dense,Flatten,Input,BatchNormalization,Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelBinarizer
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from imutils import paths

print("Imported All Necessary Libraries")

# ----------------------------
# CONFIG
# ----------------------------
DIRECTORY = r"D:\OneDrive - JK Paper Limited\Personal\AI Course\Deep Learning\Helmet_Dataset"
INIT_LR = 1e-4
EPOCHS = 20
BS = 32
MODEL_PATH = "helmet_classifier.h5"

print("[INFO] loading images...")

imagePaths = list(paths.list_images(DIRECTORY))
images = []
labels = []

for imagePath in imagePaths:
    label = imagePath.split(os.path.sep)[-2]

    image = load_img(imagePath, target_size=(224, 224))
    image = img_to_array(image)
    image = preprocess_input(image)

    images.append(image)
    labels.append(label)

images = np.array(images, dtype="float32")
labels = np.array(labels)

print("[INFO] encoding labels...")
lb = LabelBinarizer()
labels = lb.fit_transform(labels)

# ----------------------------
# TRAIN / TEST SPLIT
# ----------------------------
(train_X, test_X, train_y, test_y) = train_test_split(
    images,
    labels,
    test_size=0.2,
    stratify=labels.argmax(axis=1),
    random_state=42
)

# ----------------------------
# DATA AUGMENTATION
# ----------------------------
aug = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    horizontal_flip=True,
    fill_mode="nearest"
)

# ----------------------------
# MODEL
# ----------------------------
baseModel = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_tensor=Input(shape=(224, 224, 3))
)

headModel = baseModel.output
headModel = AveragePooling2D(pool_size=(7, 7))(headModel)
headModel = Flatten()(headModel)
headModel = Dense(128, activation="relu")(headModel)
headModel = Dropout(0.5)(headModel)
headModel = Dense(3, activation="softmax")(headModel)

model = Model(inputs=baseModel.input, outputs=headModel)

for layer in baseModel.layers:
    layer.trainable = False

# ----------------------------
# COMPILE
# ----------------------------
opt = Adam(learning_rate=INIT_LR)
model.compile(
    loss="categorical_crossentropy",
    optimizer=opt,
    metrics=["accuracy"]
)

print("[INFO] training head...")
H = model.fit(
    aug.flow(train_X, train_y, batch_size=BS),
    steps_per_epoch=len(train_X) // BS,
    validation_data=(test_X, test_y),
    epochs=EPOCHS
)

# ----------------------------
# EVALUATION
# ----------------------------
print("[INFO] evaluating network...")
predIdxs = model.predict(test_X, batch_size=BS)
predIdxs = np.argmax(predIdxs, axis=1)

print(classification_report(
    test_y.argmax(axis=1),
    predIdxs,
    target_names=lb.classes_
))

# ----------------------------
# SAVE MODEL
# ----------------------------
model.save(MODEL_PATH)
print(f"[INFO] model saved to {MODEL_PATH}")

# ----------------------------
# PLOT
# ----------------------------
plt.figure()
plt.plot(H.history["loss"], label="train_loss")
plt.plot(H.history["val_loss"], label="val_loss")
plt.plot(H.history["accuracy"], label="train_acc")
plt.plot(H.history["val_accuracy"], label="val_acc")
plt.title("Training Loss and Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Loss / Accuracy")
plt.legend()
plt.savefig("training_plot.png")
plt.show()
