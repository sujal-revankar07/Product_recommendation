# db_helper.py
import sqlite3
import json
from datetime import datetime

class DBHelper:
    def __init__(self, dbpath="app_data.sqlite"):
        self.conn = sqlite3.connect(dbpath, check_same_thread=False)
        self._create_tables()

    def _create_tables(self):
        cur = self.conn.cursor()
        cur.execute("""CREATE TABLE IF NOT EXISTS searches (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT,
                        query_image TEXT,
                        detections TEXT,
                        recommendations TEXT
                    )""")
        self.conn.commit()

    def log_search(self, query_image, detections, recommendations):
        cur = self.conn.cursor()
        cur.execute("INSERT INTO searches (timestamp, query_image, detections, recommendations) VALUES (?, ?, ?, ?)",
                    (datetime.utcnow().isoformat(), query_image, json.dumps(detections), json.dumps(recommendations)))
        self.conn.commit()
