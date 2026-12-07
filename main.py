import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from playsound import playsound
from threading import Thread

# -------------------------------
# Load Model
# -------------------------------
model = load_model("drowsiness_model_optimized.h5")

# Class labels (same as training)
class_names = ['closed', 'open', 'no_yawn', 'yawn']

# -------------------------------
# Alarm Function
# -------------------------------
alarm_status = False

def play_alarm():
    global alarm_status
    if alarm_status:
        playsound("alarm.wav")   # Put alarm.wav in same folder
        alarm_status = False

# -------------------------------
# Face Detector (Haar Cascade)
# -------------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# -------------------------------
# Start Webcam
# -------------------------------
cap = cv2.VideoCapture(0)

print("🚀 Starting Drowsiness Detection...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]

        # Preprocess
        face = cv2.resize(face, (224, 224))
        face = face.astype("float") / 255.0
        face = img_to_array(face)
        face = np.expand_dims(face, axis=0)

        # Prediction
        preds = model.predict(face, verbose=0)
        label = class_names[np.argmax(preds)]
        confidence = np.max(preds)

        # Display
        text = f"{label} ({confidence:.2f})"
        color = (0, 255, 0)

        # 🚨 Alarm Condition
        if label in ['closed', 'yawn']:
            color = (0, 0, 255)
            cv2.putText(frame, "DROWSINESS ALERT!", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

            if not alarm_status:
                alarm_status = True
                Thread(target=play_alarm).start()

        # Draw box
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Drowsiness Detection", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()