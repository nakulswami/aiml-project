"""SQLite history persistence tests."""

from __future__ import annotations

from scripts.database import (
    clear_history,
    delete_prediction,
    get_prediction,
    history_stats,
    init_db,
    list_predictions,
    save_prediction,
)


def _fake_result(probability: float = 0.81, risk: float = 78.0, band: str = "Critical") -> dict:
    return {
        "transaction": {
            "customer_id": "1234567890123456",
            "timestamp": "2026-01-01T02:00:00",
            "amount": 640.0,
            "merchant": "Test Merchant",
            "merchant_category": "shopping_net",
            "city": "Austin",
            "state": "TX",
        },
        "prediction": {"fraud_probability": probability, "predicted_fraud": True},
        "risk": {"score": risk, "band": band, "action": "Block and review"},
        "behaviour": {"score": 70.0},
        "anomaly": {"score": 95.0},
    }


def test_history_roundtrip(tmp_path) -> None:
    database = tmp_path / "history.db"
    init_db(database)
    record_id = save_prediction(_fake_result(), database)
    assert record_id > 0

    records = list_predictions(database_path=database)
    assert len(records) == 1
    assert records[0]["customer_id"] == "1234567890123456"
    assert records[0]["risk_band"] == "Critical"

    detail = get_prediction(record_id, database)
    assert detail is not None
    assert detail["payload"]["prediction"]["fraud_probability"] == 0.81

    stats = history_stats(database)
    assert stats["total"] == 1
    assert stats["flagged"] == 1
    assert stats["bands"]["Critical"] == 1


def test_filter_and_delete(tmp_path) -> None:
    database = tmp_path / "history.db"
    save_prediction(_fake_result(0.2, 20.0, "Low"), database)
    high_id = save_prediction(_fake_result(0.9, 90.0, "Critical"), database)

    assert len(list_predictions(risk_band="Low", database_path=database)) == 1
    assert len(list_predictions(risk_band="Critical", database_path=database)) == 1

    assert delete_prediction(high_id, database) is True
    assert delete_prediction(high_id, database) is False
    assert len(list_predictions(database_path=database)) == 1

    clear_history(database)
    assert list_predictions(database_path=database) == []
    assert history_stats(database)["total"] == 0
