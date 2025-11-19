import os

db_path = "students.db"
if os.path.exists(db_path):
    os.remove(db_path)
    print(f"Удалён старый файл базы: {db_path}")

from student_database import StudentDatabase

db = StudentDatabase()
print("Новая база создана и таблицы инициализированы.")
