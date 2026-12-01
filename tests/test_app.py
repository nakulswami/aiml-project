"""Flask route and JSON API tests."""

from __future__ import annotations

from scripts.database import delete_prediction, get_prediction, list_predictions


def test_main_pages_render(client) -> None:
    for path in [
        "/",
        "/analyze",
        "/history",
        "/model-insights",
        "/behavioural-insights",
    ]:
        response = client.get(path)
        assert response.status_code == 200, path
        assert b"Justice Chain" in response.data or b"Fraud" in response.data


def test_example_prefill_renders(client) -> None:
    response = client.get("/analyze?example=fraud")
    assert response.status_code == 200
    assert b"Transaction input" in response.data
    assert b"Load a fraud-like example" in response.data


def test_unknown_page_returns_404(client) -> None:
    response = client.get("/definitely-not-a-page")
    assert response.status_code == 404
    assert b"Page not found" in response.data


def test_health_endpoint(client) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "ok"
    assert payload["model_present"] is True


def test_model_info_endpoint(client) -> None:
    response = client.get("/api/model-info")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["features"] == 31
    assert payload["best_model_name"] == "Random Forest"


def test_api_predict_valid(client, sample_transaction) -> None:
    response = client.post("/api/predict", json=sample_transaction)
    assert response.status_code == 200
    payload = response.get_json()
    assert 0 <= payload["prediction"]["fraud_probability"] <= 1
    assert payload["risk"]["band"] in {"Low", "Moderate", "High", "Critical"}
    assert payload["behaviour"]["has_history"] is True
    assert payload["explanation"]["top_contributions"]


def test_api_predict_new_customer(client) -> None:
    payload = {
        "customer_id": "NEW-CUST-001",
        "amount": 640.0,
        "timestamp": "2026-03-01T02:30",
        "merchant": "Unknown Night Shop",
        "merchant_category": "shopping_net",
        "city": "Austin",
        "state": "TX",
        "customer_age": 29,
        "gender": "F",
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    result = response.get_json()
    assert result["customer_type"] == "new"
    assert result["customer"] is None
    assert result["behaviour"]["has_history"] is False
    assert result["risk"]["weights_used"]["behaviour"] == 0.0
    assert "New customer" in result["risk"]["method"]


def test_api_predict_rejects_bad_payload(client) -> None:
    response = client.post("/api/predict", json={"customer_id": "123", "amount": 0})
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_api_predict_rejects_non_object(client) -> None:
    response = client.post("/api/predict", json=["not", "an", "object"])
    assert response.status_code == 400


def test_analyze_post_saves_and_renders(client, sample_transaction) -> None:
    before = {record["id"] for record in list_predictions(limit=500)}
    try:
        response = client.post("/analyze", data=sample_transaction, follow_redirects=True)
        assert response.status_code == 200
        assert b"Combined risk assessment" in response.data
        after = {record["id"] for record in list_predictions(limit=500)}
        assert len(after - before) == 1
    finally:
        after = {record["id"] for record in list_predictions(limit=500)}
        for record_id in after - before:
            delete_prediction(record_id)


def test_analyze_new_customer_post_saves_and_renders(client) -> None:
    before = {record["id"] for record in list_predictions(limit=500)}
    form = {
        "customer_id": "__new__",
        "new_customer_id": "NEW-CUST-002",
        "amount": "320.00",
        "timestamp": "2026-03-02T23:15",
        "merchant": "New Merchant",
        "merchant_category": "misc_net",
        "city": "Austin",
        "state": "TX",
        "customer_age": "41",
        "gender": "M",
        "prior_txns_24h": "0",
    }
    try:
        response = client.post("/analyze", data=form, follow_redirects=True)
        assert response.status_code == 200
        assert b"Combined risk assessment" in response.data
        assert b"New customer" in response.data
        after = {record["id"] for record in list_predictions(limit=500)}
        new_ids = after - before
        assert len(new_ids) == 1
        record = get_prediction(next(iter(new_ids)))
        assert record is not None
        assert record["payload"]["transaction"]["customer_id"] == "NEW-CUST-002"
        assert record["payload"]["customer_type"] == "new"
        assert record["payload"]["customer"] is None
    finally:
        after = {record["id"] for record in list_predictions(limit=500)}
        for record_id in after - before:
            delete_prediction(record_id)
