import cv2
import numpy as np
import time
from threading import Thread
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from playsound import playsound
from twilio.rest import Client
import tensorflow as tf
from tensorflow.keras.models import load_model




# =========================================================
# 🔐 TWILIO CONFIGURATION
# =========================================================
ACCOUNT_SID = "AC3989c93d8d92ce8548bb5aadde036e89"
AUTH_TOKEN = "3184ab3f1c9f89dd98e840d1cdcfc929"
TWILIO_PHONE = "+19785707542"
EMERGENCY_PHONE = "+918015924543"

client = Client(ACCOUNT_SID, AUTH_TOKEN)

# =========================================================
# 🧠 LOAD MODEL
# =========================================================
model = load_model("drowsiness_model_optimized.h5", compile=False)
class_names = ['closed', 'open', 'no_yawn', 'yawn']

# =========================================================
# 🔊 ALARM SETTINGS
# =========================================================
alarm_status = False
alert_sent = False
last_alert_time = 0

def play_alarm():
    global alarm_status
    while alarm_status:
        playsound("alarm.wav")

# =========================================================
# 📩 TWILIO ALERT FUNCTION
# =========================================================
def send_alert():
    global alert_sent

    if alert_sent:
        print("⚠️ Alert already sent. Skipping...")
        return

    try:
        print("📩 Sending SMS...")
        message = client.messages.create(
            body="🚨 ALERT: Driver is drowsy! Immediate action required!",
            from_=TWILIO_PHONE,
            to=EMERGENCY_PHONE
        )
        print("✅ SMS Sent:", message.sid)

        print("📞 Making Call...")
        call = client.calls.create(
            twiml='<Response><Say>Warning. Driver is drowsy. Please take action immediately.</Say></Response>',
            from_=TWILIO_PHONE,
            to=EMERGENCY_PHONE
        )
        print("✅ Call Initiated:", call.sid)

        alert_sent = True

    except Exception as e:
        print("❌ Twilio Error:", e)

# =========================================================
# 🎯 FACE DETECTOR
# =========================================================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# =========================================================
# 🎥 CAMERA
# =========================================================
cap = cv2.VideoCapture(0)

# =========================================================
# ⚙️ VARIABLES
# =========================================================
drowsy_counter = 0
FRAME_THRESHOLD = 10

print("🚀 Drowsiness Detection Started...")

# =========================================================
# 🔄 MAIN LOOP
# =========================================================
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Camera Error")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]

        # Preprocessing
        face = cv2.resize(face, (224, 224))
        face = face.astype("float") / 255.0
        face = img_to_array(face)
        face = np.expand_dims(face, axis=0)

        # Prediction
        preds = model.predict(face, verbose=0)
        label = class_names[np.argmax(preds)]
        confidence = np.max(preds)

        color = (0, 255, 0)

        # =================================================
        # 🚨 DROWSINESS DETECTION
        # =================================================
        if label in ['closed', 'yawn']:
            drowsy_counter += 1
            print("⚠️ Drowsy Frame Count:", drowsy_counter)

            color = (0, 0, 255)

            cv2.putText(frame, "DROWSINESS ALERT!", (40, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

            # 🔊 Alarm
            if not alarm_status:
                alarm_status = True
                Thread(target=play_alarm, daemon=True).start()

            # 📩 Twilio Alert (with delay control)
            if drowsy_counter >= FRAME_THRESHOLD:
                current_time = time.time()

                # prevent repeated alerts (30 sec gap)
                if not alert_sent and (current_time - last_alert_time > 30):
                    print("🚨 Triggering Twilio Alert...")
                    Thread(target=send_alert, daemon=True).start()
                    last_alert_time = current_time

        else:
            # Reset only counter & alarm
            drowsy_counter = 0
            alarm_status = False

        # =================================================
        # 🖼️ DISPLAY
        # =================================================
        text = f"{label} ({confidence:.2f})"
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("🚗 Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =========================================================
# 🧹 CLEANUP
# =========================================================
cap.release()
cv2.destroyAllWindows()