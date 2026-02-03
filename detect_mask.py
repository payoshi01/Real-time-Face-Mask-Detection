import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model
model = load_model("mask_model.h5")

# Load face detector
face = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

if face.empty():
    print("Error loading haarcascade file")

cam = cv2.VideoCapture(0)

while True:
    ret, frame = cam.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi = frame[y:y+h, x:x+w]
        roi = cv2.resize(roi, (100, 100))
        roi = roi / 255.0
        roi = np.reshape(roi, (1, 100, 100, 3))

        pred = model.predict(roi, verbose=0)

        label = "Mask" if pred[0][0] < 0.5 else "No Mask"
        color = (0, 255, 0) if label == "Mask" else (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Face Mask Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
