import cv2
import numpy as np
from tensorflow.keras.models import load_model
from gtts import gTTS
from playsound import playsound
import threading
import tempfile


model = load_model("model/emotion_model.h5")
emotion_labels = ['Colère', 'Dégoût', 'Peur', 'Heureux', 'Triste', 'Surpris', 'Neutre']


cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)  # index 1 pour ta caméra
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def predict_emotion(face_gray):
    face_resized = cv2.resize(face_gray, (48,48))
    face_resized = face_resized.astype('float32') / 255.0
    face_resized = np.expand_dims(face_resized, axis=(0,-1))
    prediction = model.predict(face_resized)
    return emotion_labels[np.argmax(prediction)]


def speak(text):
    def _speak(text):
        with tempfile.NamedTemporaryFile(delete=True, suffix=".mp3") as fp:
            tts = gTTS(text=text, lang='fr')
            tts.save(fp.name)
            playsound(fp.name)
    threading.Thread(target=_speak, args=(text,), daemon=True).start()


while True:
    ret, frame = cap.read()
    if not ret:
        print("Impossible de récupérer l'image")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        if w < 10 or h < 10:
            continue
        face_gray = gray[y:y+h, x:x+w]
        emotion = predict_emotion(face_gray)

       
        cv2.putText(frame, emotion, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)

        
        texte = f"Tu as l'air {emotion} aujourd'hui !"
        speak(texte)

    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):  
        break

cap.release()
cv2.destroyAllWindows()
