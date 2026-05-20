import sqlite3

DB_PATH = "data/evaluation_results.db"

def get_db_connection():
    # Open a connection to the local SQLite evaluation database.
    conn = sqlite3.connect(DB_PATH)
    return conn

def init_db():
    # Create the evaluation results table if it does not already exist.
    with get_db_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS evaluation_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model TEXT NOT NULL,
                prompt TEXT NOT NULL,
                response TEXT NOT NULL,
                reference_answer TEXT,
                evaluation_type TEXT NOT NULL,
                metric TEXT NOT NULL,
                score REAL NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

def save_evaluation_result(model, prompt, response, reference_answer, evaluation_type, metric, score):
    # Persist one evaluation result row into the database.
    with get_db_connection() as conn:
        conn.execute("""
            INSERT INTO evaluation_results
            (model, prompt, response, reference_answer, evaluation_type, metric, score)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            model,
            prompt,
            response,
            reference_answer,
            evaluation_type,
            metric,
            float(score),
        ))

def fetch_evaluation_results(model: str = None):
    # Load evaluation results, optionally filtering by model name.
    with get_db_connection() as conn:
        conn.row_factory = sqlite3.Row

        if model:
            cursor = conn.execute(
                "SELECT * FROM evaluation_results WHERE model = ?",
                (model,)
            )
        else:
            cursor = conn.execute("SELECT * FROM evaluation_results")

        return [dict(row) for row in cursor.fetchall()]