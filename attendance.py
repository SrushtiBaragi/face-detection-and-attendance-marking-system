import cv2
import os
import csv
from datetime import datetime

# Load the trained recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")

# Load the face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Dataset folder (contains registered names)
dataset_path = "dataset"
names = os.listdir(dataset_path)

# Attendance CSV file
attendance_file = "attendance.csv"

cap = cv2.VideoCapture(0)
marked = set()  # To avoid duplicate marking

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        id_, confidence = recognizer.predict(face)

        if confidence < 70:
            name = names[id_]

            if name not in marked:
                # Write to CSV
                with open(attendance_file, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([name, datetime.now()])
                marked.add(name)
        else:
            name = "Unknown"

        # Display name on camera
        cv2.putText(frame, name, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

    cv2.imshow("Attendance System", frame)

    if cv2.waitKey(1) == 27:  # Press ESC to exit
        break

cap.release()
cv2.destroyAllWindows()