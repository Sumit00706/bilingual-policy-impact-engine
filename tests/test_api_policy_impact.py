from fastapi.testclient import TestClient

import api.main as api_main
from api.main import create_app


def test_impact_endpoint_returns_service_unavailable_without_profile_corpus(monkeypatch, tmp_path):
    monkeypatch.setattr(api_main, "PROJECT_ROOT", tmp_path)
    client = TestClient(create_app())

    response = client.post(
        "/api/v1/simulate-impact",
        json={
            "draft_text": "Agra beneficiaries shall receive a subsidy up to 5 lakh.",
            "domain": "up_state_policy",
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "policy_corpus_unavailable"


def test_impact_endpoint_screens_draft_with_bundled_sample_corpus():
    client = TestClient(create_app())

    response = client.post(
        "/api/v1/simulate-impact",
        json={
            "draft_text": "Agra beneficiaries shall receive a subsidy up to 5 lakh.",
            "domain": "up_state_policy",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["domain"] == "up_state_policy"
    assert payload["human_review_required"] is True
    assert payload["retrieved_chunks"] > 0


def test_impact_endpoint_rejects_unsupported_domain():
    client = TestClient(create_app())

    response = client.post(
        "/api/v1/simulate-impact",
        json={"draft_text": "A sufficiently long draft clause here.", "domain": "diplomacy"},
    )

    assert response.status_code == 422
