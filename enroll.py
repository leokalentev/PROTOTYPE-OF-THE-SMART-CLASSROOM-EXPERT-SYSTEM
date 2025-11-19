import cv2
import numpy as np
import random
from student_database import StudentDatabase

if __name__ == '__main__':
    db = StudentDatabase()
    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_eye.xml'
    )

    first_names = ["Алексей", "Иван", "Дмитрий"]
    last_names  = ["Иванов", "Петров", "Сидоров", "Кузнецов", "Смирнов", "Васильев"]
    all_interests = [
        "Футбол", "Компьютерные игры", "Рисование",
        "Музыка", "Чтение", "Путешествия",
        "Кулинария", "Фотография", "Кино", "Танцы"
    ]
    prog_langs = ["Java", "Python", "Kotlin", "C++", "C#"]

    last_row = db.get_last_pid() if hasattr(db, 'get_last_pid') else None
    next_pid = 0 if last_row is None else last_row + 1

    print('Нажмите s для сохранения нового лица, q для выхода')
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)
        for (x, y, w, h) in faces:
            roi = gray[y:y+h, x:x+w]
            eyes = eye_cascade.detectMultiScale(roi, 1.1, 10)
            if len(eyes) >= 2:
                hist = cv2.calcHist([roi], [0], None, [256], [0,256])
                hist = cv2.normalize(hist, hist).flatten()
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
                cv2.putText(frame, 'Press s to enroll', (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        cv2.imshow('Enroll', frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('s') and len(faces) > 0:
            x, y, w, h = faces[0]
            roi = gray[y:y+h, x:x+w]
            eyes = eye_cascade.detectMultiScale(roi, 1.1, 10)
            if len(eyes) >= 2:
                hist = cv2.calcHist([roi], [0], None, [256], [0,256])
                hist = cv2.normalize(hist, hist).flatten()

                first = random.choice(first_names)
                last = random.choice(last_names)
                scores = {
                    "Математика":   random.randint(3, 5),
                    "Русский":      random.randint(3, 5),
                    "Информатика":  random.randint(3, 5)
                }
                interests = random.sample(all_interests, 2)
                lang = random.choice(prog_langs)

                db.add_student(next_pid, first, last, scores, interests, lang, hist)
                print(f'Enrolled pid={next_pid}: {first} {last}, {scores}, {interests}, {lang}')
                next_pid += 1

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
