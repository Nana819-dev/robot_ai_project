import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os


model_path = os.path.join("model", "emotion_model.h5")
model = load_model(model_path)


EMOTIONS = ["Colere", "Degoût", "Peur", "Heureux", "Triste", "Surprise", "Neutre"]

def detect_emotion(face_img):
    """
    Prend une image de visage (BGR)
    Retourne l'émotion détectée
    """
    face_img = cv2.resize(face_img, (48, 48))
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    face_img = face_img / 255.0
    face_img = face_img.reshape(1, 48, 48, 1)

    prediction = model.predict(face_img, verbose=0)
    emotion_index = np.argmax(prediction)

    return EMOTIONS[emotion_index]
