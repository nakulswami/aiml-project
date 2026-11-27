"""Flask route and JSON API tests."""

from __future__ import annotations

from scripts.database import delete_prediction, list_predictions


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
        assert b"FraudShield" in response.data or b"Fraud" in response.data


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
