"""Builds a tiny BIRD-shaped dataset (one SQLite DB per split) for tests and CPU smoke runs."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

SCHEMA = """
CREATE TABLE students (id INTEGER PRIMARY KEY, name TEXT, year INTEGER, gpa REAL);
CREATE TABLE courses (id INTEGER PRIMARY KEY, title TEXT, dept TEXT, credits INTEGER);
CREATE TABLE enrollments (student_id INTEGER REFERENCES students(id), course_id INTEGER REFERENCES courses(id), grade TEXT);
"""

STUDENTS = [(1, "Asha", 1, 3.9), (2, "Ben", 2, 3.1), (3, "Chen", 2, 3.6), (4, "Dana", 3, 2.8), (5, "Eli", 4, 3.3)]
COURSES = [(1, "Databases", "CS", 3), (2, "Statistics", "STAT", 4), (3, "Algorithms", "CS", 4), (4, "Ethics", "PHIL", 2)]
ENROLL = [(1, 1, "A"), (1, 3, "A"), (2, 1, "B"), (3, 2, "A"), (3, 3, "B"), (4, 4, "C"), (5, 1, "B"), (5, 2, "A")]

QUESTIONS = [
    ("How many students are in year 2?", "", "SELECT COUNT(*) FROM students WHERE year = 2", "simple"),
    ("List the titles of CS courses.", "CS refers to dept = 'CS'", "SELECT title FROM courses WHERE dept = 'CS'", "simple"),
    ("Which students got an A in Databases?", "",
     "SELECT s.name FROM students s JOIN enrollments e ON s.id = e.student_id JOIN courses c ON c.id = e.course_id "
     "WHERE c.title = 'Databases' AND e.grade = 'A'", "moderate"),
    ("What is the average GPA of students enrolled in any CS course?", "CS refers to dept = 'CS'",
     "SELECT AVG(gpa) FROM students WHERE id IN (SELECT e.student_id FROM enrollments e JOIN courses c "
     "ON c.id = e.course_id WHERE c.dept = 'CS')", "challenging"),
    ("Which students are in year 9?", "", "SELECT name FROM students WHERE year = 9", "simple"),  # empty gold
    ("Broken gold example.", "", "SELECT nope FROM students", "simple"),  # gold errors -> dropped
]


def build(root: Path) -> Path:
    for split, db_id in [("train", "school_a"), ("dev", "school_b")]:
        db_dir = root / f"{split}_databases" / db_id
        db_dir.mkdir(parents=True, exist_ok=True)
        db = db_dir / f"{db_id}.sqlite"
        db.unlink(missing_ok=True)
        conn = sqlite3.connect(db)
        conn.executescript(SCHEMA)
        conn.executemany("INSERT INTO students VALUES (?,?,?,?)", STUDENTS)
        conn.executemany("INSERT INTO courses VALUES (?,?,?,?)", COURSES)
        conn.executemany("INSERT INTO enrollments VALUES (?,?,?)", ENROLL)
        conn.commit()
        conn.close()
        items = [
            {"question_id": i, "db_id": db_id, "question": q, "evidence": ev, "SQL": sql, "difficulty": d}
            for i, (q, ev, sql, d) in enumerate(QUESTIONS)
        ]
        (root / f"{split}.json").write_text(json.dumps(items, indent=1))
    return root


if __name__ == "__main__":
    print(build(Path(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/bird_mini")))
