import cv2
import os

name = input("Enter student name: ")

dataset_path = "dataset"
if not os.path.exists(dataset_path):
    os.makedirs(dataset_path)

student_path = os.path.join(dataset_path, name)
if not os.path.exists(student_path):
    os.makedirs(student_path)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0)
count = 0

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1
        face = gray[y:y+h, x:x+w]
        cv2.imwrite(f"{student_path}/{count}.jpg", face)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

    cv2.imshow("Register Face", frame)

    if cv2.waitKey(1) == 27 or count >= 50:
        break

cap.release()
cv2.destroyAllWindows()

print("Registration Completed!")
