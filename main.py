import cv2
import threading
import time
from flask import Flask, render_template, redirect, request

from student_database import StudentDatabase

app = Flask(__name__)

db = StudentDatabase()
present_students = {}
recognition_thread = None
recognition_running = False

def recognize_loop():
    global recognition_running
    recognition_running = True

    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_eye.xml'
    )

    while recognition_running:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)
        for (x, y, w, h) in faces:
            roi = gray[y:y+h, x:x+w]
            eyes = eye_cascade.detectMultiScale(roi, 1.1, 10)
            if len(eyes) >= 2:
                hist = cv2.calcHist([roi], [0], None, [256], [0, 256])
                hist = cv2.normalize(hist, hist).flatten()
                pid = db.find_match(hist)
                if pid is not None:
                    if pid not in present_students:
                        present_students[pid] = True
                        print(f"Ученик с pid={pid} присутствует на паре")
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(frame, f'ID:{pid}', (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow('Recognition', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        time.sleep(0.1)

    cap.release()
    cv2.destroyAllWindows()
    recognition_running = False

@app.route('/')
def index():
    students_data = []
    for pid in present_students:
        s = db.get_student(pid)
        if not s:
            continue
        recs = db.recommend_classes(pid)
        students_data.append({
            'pid': s['pid'],
            'first_name': s['first_name'],
            'last_name': s['last_name'],
            'interests': s['interests'],
            'lang': s['lang'],
            'scores': s['scores'],
            'recs': recs
        })

    total_present = len(students_data)
    return render_template('index.html', students=students_data, total=total_present, recognition_running=recognition_running)

@app.route('/start_recognition', methods=['POST'])
def start_recognition():
    global recognition_thread, recognition_running
    if not recognition_running:
        recognition_thread = threading.Thread(target=recognize_loop, daemon=True)
        recognition_thread.start()
    return redirect('/')

@app.route('/stop_recognition', methods=['POST'])
def stop_recognition():
    global recognition_running
    recognition_running = False
    return redirect('/')

@app.route('/delete/<int:pid>', methods=['POST'])
def delete_student(pid):
    db.delete_student(pid)
    present_students.pop(pid, None)
    return redirect('/')

@app.route('/edit/<int:pid>', methods=['GET', 'POST'])
def edit_student(pid):
    student = db.get_student(pid)
    if not student:
        return redirect('/')

    if request.method == 'POST':
        math_score = int(request.form.get('math_score', 2))
        rus_score = int(request.form.get('rus_score', 2))
        inf_score = int(request.form.get('inf_score', 2))
        math_score = min(5, max(2, math_score))
        rus_score = min(5, max(2, rus_score))
        inf_score = min(5, max(2, inf_score))

        new_scores = {
            'Математика': math_score,
            'Русский': rus_score,
            'Информатика': inf_score
        }
        db.update_scores(pid, new_scores)
        return redirect('/')

    return render_template('edit.html', student=student)

@app.route('/reset', methods=['POST'])
def reset_attendance():
    present_students.clear()
    return redirect('/')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
