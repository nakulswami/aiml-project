"""SQLite persistence for dashboard prediction history.

The database stores only what the user submits in the demo plus the model's
output.  It is intentionally separate from the training CSV and is safe to
delete: the application recreates it on start-up.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.config import DEFAULT_DATABASE_PATH


def _connect(database_path: Path | str = DEFAULT_DATABASE_PATH) -> sqlite3.Connection:
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


def init_db(database_path: Path | str = DEFAULT_DATABASE_PATH) -> None:
    """Create the predictions table if it does not exist."""

    with _connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                customer_id TEXT NOT NULL,
                transaction_timestamp TEXT,
                amount REAL NOT NULL,
                merchant TEXT,
                merchant_category TEXT,
                city TEXT,
                state TEXT,
                fraud_probability REAL NOT NULL,
                predicted_fraud INTEGER NOT NULL,
                risk_score REAL NOT NULL,
                risk_band TEXT NOT NULL,
                action TEXT NOT NULL,
                behaviour_score REAL NOT NULL,
                anomaly_score REAL NOT NULL,
                payload TEXT NOT NULL
            )
            """
        )
        connection.commit()


def save_prediction(
    result: dict[str, Any],
    database_path: Path | str = DEFAULT_DATABASE_PATH,
) -> int:
    """Persist one prediction result and return its row id."""

    init_db(database_path)
    transaction = result.get("transaction", {})
    risk = result.get("risk", {})
    prediction = result.get("prediction", {})
    behaviour = result.get("behaviour", {})
    anomaly = result.get("anomaly", {})

    with _connect(database_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO predictions (
                created_at, customer_id, transaction_timestamp, amount,
                merchant, merchant_category, city, state, fraud_probability,
                predicted_fraud, risk_score, risk_band, action, behaviour_score,
                anomaly_score, payload
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                str(transaction.get("customer_id", "unknown")),
                str(transaction.get("timestamp", "")),
                float(transaction.get("amount", 0.0)),
                str(transaction.get("merchant", "")),
                str(transaction.get("merchant_category", "")),
                str(transaction.get("city", "")),
                str(transaction.get("state", "")),
                float(prediction.get("fraud_probability", 0.0)),
                int(bool(prediction.get("predicted_fraud", False))),
                float(risk.get("score", 0.0)),
                str(risk.get("band", "Unknown")),
                str(risk.get("action", "")),
                float(behaviour.get("score", 0.0)),
                float(anomaly.get("score", 0.0)),
                json.dumps(result, default=str),
            ),
        )
        connection.commit()
        return int(cursor.lastrowid)


def list_predictions(
    limit: int = 100,
    risk_band: str | None = None,
    database_path: Path | str = DEFAULT_DATABASE_PATH,
) -> list[dict[str, Any]]:
    init_db(database_path)
    query = "SELECT * FROM predictions"
    parameters: list[Any] = []
    if risk_band:
        query += " WHERE risk_band = ?"
        parameters.append(risk_band)
    query += " ORDER BY id DESC LIMIT ?"
    parameters.append(int(limit))

    with _connect(database_path) as connection:
        rows = connection.execute(query, parameters).fetchall()
    return [dict(row) for row in rows]


def get_prediction(
    prediction_id: int,
    database_path: Path | str = DEFAULT_DATABASE_PATH,
) -> dict[str, Any] | None:
    init_db(database_path)
    with _connect(database_path) as connection:
        row = connection.execute(
            "SELECT * FROM predictions WHERE id = ?", (int(prediction_id),)
        ).fetchone()
    if row is None:
        return None
    record = dict(row)
    record["payload"] = json.loads(record["payload"])
    return record


def history_stats(
    database_path: Path | str = DEFAULT_DATABASE_PATH,
) -> dict[str, Any]:
    init_db(database_path)
    with _connect(database_path) as connection:
        total = connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        flagged = connection.execute(
            "SELECT COUNT(*) FROM predictions WHERE predicted_fraud = 1"
        ).fetchone()[0]
        bands = connection.execute(
            "SELECT risk_band, COUNT(*) AS count FROM predictions "
            "GROUP BY risk_band ORDER BY count DESC"
        ).fetchall()
        average = connection.execute(
            "SELECT AVG(risk_score), AVG(fraud_probability) FROM predictions"
        ).fetchone()
    return {
        "total": int(total),
        "flagged": int(flagged),
        "bands": {row["risk_band"]: int(row["count"]) for row in bands},
        "average_risk_score": round(float(average[0]), 1) if average[0] else 0.0,
        "average_probability": round(float(average[1]), 4) if average[1] else 0.0,
    }


def delete_prediction(
    prediction_id: int,
    database_path: Path | str = DEFAULT_DATABASE_PATH,
) -> bool:
    init_db(database_path)
    with _connect(database_path) as connection:
        cursor = connection.execute(
            "DELETE FROM predictions WHERE id = ?", (int(prediction_id),)
        )
        connection.commit()
    return cursor.rowcount > 0


def clear_history(database_path: Path | str = DEFAULT_DATABASE_PATH) -> None:
    init_db(database_path)
    with _connect(database_path) as connection:
        connection.execute("DELETE FROM predictions")
        connection.commit()
