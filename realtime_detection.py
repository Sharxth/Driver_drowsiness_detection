import cv2
import numpy as np
from tensorflow.keras.models import load_model
import time
import serial

# ----------------------------
# Load trained CNN model
# ----------------------------
model = load_model('model.h5')
img_size = 24

# ----------------------------
# Load Haar cascades
# ----------------------------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# ----------------------------
# Start webcam and serial port
# ----------------------------
cap = cv2.VideoCapture(0)

try:
    ser = serial.Serial('/dev/tty.usbserial-0001', 9600, timeout=1)
    time.sleep(2)  # Allow ESP32 to reset
    print("✅ ESP32 connected successfully.")
except Exception as e:
    print("⚠️ Could not connect to ESP32:", e)
    ser = None  # continue without serial

closed_eyes_frames = 0
drowsy_threshold = 15  # ~0.5s of eyes closed

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(100, 100))

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        roi_gray = gray[y:y + h, x:x + w]

        eyes = eye_cascade.detectMultiScale(roi_gray[0:h // 2], scaleFactor=1.1, minNeighbors=7, minSize=(25, 25))

        if len(eyes) == 0:
            # No eyes detected → assume closed
            closed_eyes_frames += 1
            cv2.putText(frame, "Closed", (x + 30, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            for (ex, ey, ew, eh) in eyes[:2]:
                margin = 5
                x1 = max(0, ex - margin)
                y1 = max(0, ey - margin)
                x2 = min(roi_gray.shape[1], ex + ew + margin)
                y2 = min(roi_gray.shape[0], ey + eh + margin)

                eye_img = roi_gray[y1:y2, x1:x2]
                eye_img = cv2.resize(eye_img, (img_size, img_size))
                eye_img = cv2.equalizeHist(eye_img)
                eye_img = eye_img.reshape(1, img_size, img_size, 1) / 255.0

                prediction = model.predict(eye_img, verbose=0)
                if prediction[0][0] < 0.6:
                    label = "Open"
                    closed_eyes_frames = 0
                    if ser:
                        ser.write(b'0')  # Send '0' for open
                else:
                    label = "Closed"
                    closed_eyes_frames += 1
                    if ser:
                        ser.write(b'1')  # Send '1' for closed

                color = (0, 255, 0) if label == "Open" else (0, 0, 255)
                cv2.putText(frame, label, (x + ex, y + ey - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                cv2.rectangle(frame, (x + ex, y + ey), (x + ex + ew, y + ey + eh), color, 2)

    # ----------------------------
    # Drowsiness Alert + ESP32 Buzzer
    # ----------------------------
    if closed_eyes_frames >= drowsy_threshold:
        cv2.putText(frame, "WAKE UP! DROWSY ALERT", (50, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        if ser:
            ser.write(b'1')  # Keep buzzer ON while drowsy
    else:
        if ser:
            ser.write(b'0')  # Ensure buzzer OFF when awake

    cv2.imshow('Driver Drowsiness Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
if ser:
    ser.close()
cv2.destroyAllWindows()
