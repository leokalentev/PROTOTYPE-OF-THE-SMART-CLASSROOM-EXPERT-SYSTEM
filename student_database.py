import sqlite3
import threading
import pickle
import numpy as np
import cv2

import skfuzzy as fuzz
from skfuzzy import control as ctrl

class StudentDatabase:
    def __init__(self, db_path="students.db"):
        self.db_path = db_path
        self.lock = threading.Lock()
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            c.execute('''
                CREATE TABLE IF NOT EXISTS students (
                    pid INTEGER PRIMARY KEY,
                    first_name TEXT,
                    last_name TEXT,
                    math_score INTEGER,
                    rus_score INTEGER,
                    inf_score INTEGER,
                    interests TEXT,
                    lang TEXT
                )
            ''')
            c.execute('''
                CREATE TABLE IF NOT EXISTS face_descriptors (
                    pid INTEGER PRIMARY KEY,
                    descriptor BLOB,
                    FOREIGN KEY(pid) REFERENCES students(pid)
                )
            ''')
            conn.commit()

    def add_student(self, pid, first_name, last_name, scores, interests, lang, face_descriptor: np.ndarray):
        with self.lock, sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            c.execute('''
                INSERT OR REPLACE INTO students
                (pid, first_name, last_name, math_score, rus_score, inf_score, interests, lang)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                pid, first_name, last_name,
                scores['Математика'], scores['Русский'], scores['Информатика'],
                ", ".join(interests), lang
            ))
            blob = pickle.dumps(face_descriptor)
            c.execute('''
                INSERT OR REPLACE INTO face_descriptors (pid, descriptor)
                VALUES (?, ?)
            ''', (pid, blob))
            conn.commit()

    def find_match(self, face_descriptor: np.ndarray, threshold=0.7):
        best_pid, best_score = None, threshold
        with sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            c.execute('SELECT pid, descriptor FROM face_descriptors')
            for pid, blob in c.fetchall():
                known = pickle.loads(blob)
                score = cv2.compareHist(face_descriptor, known, cv2.HISTCMP_CORREL)
                if score > best_score:
                    best_pid, best_score = pid, score
        return best_pid

    def get_student(self, pid):
        with sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            c.execute('SELECT * FROM students WHERE pid=?', (pid,))
            row = c.fetchone()
            if not row:
                return None
            return {
                'pid': row[0],
                'first_name': row[1],
                'last_name': row[2],
                'scores': {
                    'Математика': row[3],
                    'Русский': row[4],
                    'Информатика': row[5]
                },
                'interests': row[6].split(', '),
                'lang': row[7]
            }

    def update_scores(self, pid, new_scores):
        with self.lock, sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            c.execute('''
                UPDATE students
                SET math_score = ?, rus_score = ?, inf_score = ?
                WHERE pid = ?
            ''', (
                new_scores['Математика'],
                new_scores['Русский'],
                new_scores['Информатика'],
                pid
            ))
            conn.commit()

    def delete_student(self, pid):
        with self.lock, sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            c.execute('DELETE FROM face_descriptors WHERE pid=?', (pid,))
            c.execute('DELETE FROM students WHERE pid=?', (pid,))
            conn.commit()

    def get_last_pid(self):
        with sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            c.execute('SELECT MAX(pid) FROM students')
            row = c.fetchone()
            return None if row is None or row[0] is None else row[0]

    def recommend_classes(self, pid):
        student = self.get_student(pid)
        if not student:
            return []

        interests = student['interests']

        sport = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'sport')
        art = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'art')
        music = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'music')
        reading = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'reading')

        sports_club = ctrl.Consequent(np.arange(0, 10.1, 0.1), 'sports_club')
        art_club = ctrl.Consequent(np.arange(0, 10.1, 0.1), 'art_club')
        music_club = ctrl.Consequent(np.arange(0, 10.1, 0.1), 'music_club')
        book_club = ctrl.Consequent(np.arange(0, 10.1, 0.1), 'book_club')

        for var in (sport, art, music, reading):
            var['low'] = fuzz.trimf(var.universe, [0.0, 0.0, 0.5])
            var['high'] = fuzz.trimf(var.universe, [0.5, 1.0, 1.0])

        for var in (sports_club, art_club, music_club, book_club):
            var['low'] = fuzz.trimf(var.universe, [0.0, 0.0, 5.0])
            var['medium'] = fuzz.trimf(var.universe, [0.0, 5.0, 10.0])
            var['high'] = fuzz.trimf(var.universe, [5.0, 10.0, 10.0])

        rules = []
        rules.append(ctrl.Rule(sport['high'], sports_club['high']))
        rules.append(ctrl.Rule(sport['low'], sports_club['low']))
        rules.append(ctrl.Rule(art['high'], art_club['high']))
        rules.append(ctrl.Rule(art['low'], art_club['low']))
        rules.append(ctrl.Rule(music['high'], music_club['high']))
        rules.append(ctrl.Rule(music['low'], music_club['low']))
        rules.append(ctrl.Rule(reading['high'], book_club['high']))
        rules.append(ctrl.Rule(reading['low'], book_club['low']))
        rules.append(ctrl.Rule(sport['high'] & music['low'], sports_club['medium']))

        recommendation_ctrl = ctrl.ControlSystem(rules)
        recommendation = ctrl.ControlSystemSimulation(recommendation_ctrl)

        recommendation.input['sport'] = 1.0 if 'Футбол' in interests or 'Спорт' in interests else 0.0
        recommendation.input['art'] = 1.0 if any(x in interests for x in ['Рисование', 'Фотография', 'Кино']) else 0.0
        recommendation.input['music'] = 1.0 if 'Музыка' in interests else 0.0
        recommendation.input['reading'] = 1.0 if 'Чтение' in interests else 0.0

        recommendation.compute()

        scores = {
            'Спортивная секция': recommendation.output['sports_club'],
            'Кружок рисования / искусства': recommendation.output['art_club'],
            'Музыкальная студия': recommendation.output['music_club'],
            'Книжный клуб': recommendation.output['book_club']
        }

        sorted_recommendations = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return [f"{name} (оценка: {score:.1f})" for name, score in sorted_recommendations]
