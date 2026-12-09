import json
import os
import sqlite3

from docx import Document

from case_1.agent.config import agent_config


def seed_all() -> None:
    data_dir = agent_config.data_dir
    docx_path = os.path.join(data_dir, agent_config.docx_file)
    json_path = os.path.join(data_dir, agent_config.json_file)
    db_path = os.path.join(data_dir, agent_config.db_file)

    # Каждый тип источника лежит в своём каталоге — при индексации для
    # каждого каталога будет создана отдельная векторная БД.
    for path in (docx_path, json_path, db_path):
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)

    seed_docx(docx_path)
    seed_json(json_path)
    seed_db(db_path)
    print(f"Тестовые данные созданы в каталоге: {data_dir}")
    print("Каталоги для индексации:")
    print(f"  {os.path.dirname(docx_path)}")
    print(f"  {os.path.dirname(json_path)}")
    print(f"  {os.path.dirname(db_path)}")


def seed_docx(path: str) -> None:
    doc = Document()
    doc.add_heading("Политика компании «Альфа»", 0)

    doc.add_heading("Отпуска", 1)
    doc.add_paragraph(
        "Каждому сотруднику компании «Альфа» ежегодно предоставляется "
        "28 календарных дней оплачиваемого отпуска."
    )
    doc.add_paragraph(
        "Неиспользованные дни отпуска переносятся на следующий год, но не более 14 дней."
    )
    doc.add_paragraph(
        "Заявление на отпуск подаётся в отдел кадров не позднее чем за 14 дней до начала отпуска."
    )

    doc.add_heading("Испытательный срок", 1)
    doc.add_paragraph("Испытательный срок для новых сотрудников составляет 3 месяца.")
    doc.add_paragraph(
        "Для принятых по срочному трудовому договору на срок до 6 месяцев "
        "испытательный срок — 2 недели."
    )

    doc.add_heading("Режим работы", 1)
    doc.add_paragraph(
        "Стандартный график работы: понедельник–пятница, с 9:00 до 18:00, "
        "обеденный перерыв с 13:00 до 14:00."
    )

    doc.add_heading("Удалённая работа", 1)
    _ = doc.add_paragraph(
        "Сотрудники могут работать удалённо до 2 дней в неделю "
        "по согласованию с непосредственным руководителем."
    )

    _ = doc.add_heading("Командировки", 1)
    _ = doc.add_paragraph(
        "Компенсация проезда и проживания в командировках оплачивается "
        "по фактическим расходам при наличии подтверждающих документов."
    )
    doc.save(path)


def seed_json(path: str) -> None:
    data = {
        "company": {
            "name": "ООО «Альфа»",
            "industry": "IT",
            "founded": "2015-04-01",
            "headquarters": "Москва",
        },
        "employees": [
            {
                "name": "Иван Иванов",
                "position": "Ведущий разработчик",
                "department": "Разработка",
                "email": "i.ivanov@alpha.example",
                "hire_date": "2021-03-15",
                "grade": "senior",
            },
            {
                "name": "Мария Петрова",
                "position": "HR-менеджер",
                "department": "Кадры",
                "email": "m.petrova@alpha.example",
                "hire_date": "2019-09-02",
                "grade": "middle",
            },
            {
                "name": "Алексей Смирнов",
                "position": "Аналитик данных",
                "department": "Аналитика",
                "email": "a.smirnov@alpha.example",
                "hire_date": "2022-11-21",
                "grade": "middle",
            },
        ],
        "offices": [
            {"city": "Москва", "address": "ул. Ленина, 10", "floors": 4},
            {"city": "Санкт-Петербург", "address": "Невский пр., 20", "floors": 2},
        ],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def seed_db(path: str) -> None:
    if os.path.exists(path):
        os.remove(path)
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE departments (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            floor INTEGER
        );
        CREATE TABLE employees (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            department_id INTEGER,
            position TEXT,
            salary INTEGER,
            hire_date TEXT,
            vacation_days INTEGER
        );
        INSERT INTO departments (id, name, floor) VALUES
            (1, 'Разработка', 3),
            (2, 'Кадры', 1),
            (3, 'Аналитика', 2);
        """
    )
    employees = [
        (1, "Иван Иванов", 1, "Ведущий разработчик", 250000, "2021-03-15", 20),
        (2, "Мария Петрова", 2, "HR-менеджер", 180000, "2019-09-02", 20),
        (3, "Алексей Смирнов", 3, "Аналитик данных", 200000, "2022-11-21", 20),
    ]
    conn.executemany(
        "INSERT INTO employees (id, name, department_id, position, salary, hire_date, vacation_days) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        employees,
    )
    conn.commit()
    conn.close()
