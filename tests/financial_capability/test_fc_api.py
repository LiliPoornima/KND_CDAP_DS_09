"""FastAPI ASGI / TestClient tests for Component 03 (Financial Well-being & Capability) endpoints."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from backend.src.financial_capability import fc_predictor
from frontend.api.routes_financial_capability import router as fc_router
from frontend.api.routes_integrated import router as integrated_router
from frontend.financial_capability.constants import EXAMPLE_RESPONSE

pytestmark = pytest.mark.skipif(
    not fc_predictor.artifacts_available(),
    reason="Saved financial capability model artifacts are required for API endpoint tests.",
)


class _SyncASGIClient:
    """Compatibility wrapper around httpx.ASGITransport for httpx>=0.28 + Starlette."""

    def __init__(self, app: FastAPI) -> None:
        self._app = app

    def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        async def _send() -> httpx.Response:
            transport = httpx.ASGITransport(app=self._app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
                return await ac.request(method, url, **kwargs)

        return asyncio.run(_send())

    def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("POST", url, **kwargs)


@pytest.fixture(scope="module")
def client() -> _SyncASGIClient:
    app = FastAPI()
    app.include_router(fc_router)
    app.include_router(integrated_router)
    return _SyncASGIClient(app)


def test_overview_endpoint_returns_expected_metadata(client: _SyncASGIClient) -> None:
    resp = client.get("/api/financial-capability/overview")
    assert resp.status_code == 200
    data = resp.json()
    meta = data["metadata"]
    assert meta["selected_model"] in ("XGBoost", "Random Forest")
    assert meta["dataset"]["validation"]["n_valid_target_rows"] > 0
    assert meta["features"]["n_features"] == 31
    assert meta["test_metrics"][meta["selected_model"]]["macro_f1"] > 0


def test_schema_data_quality_and_model_performance(client: _SyncASGIClient) -> None:
    schema_resp = client.get("/api/financial-capability/schema")
    assert schema_resp.status_code == 200
    schema = schema_resp.json()
    assert len(schema["specs"]) == 24
    assert len(schema["changeable_specs"]) == 24

    dq_resp = client.get("/api/financial-capability/data-quality")
    assert dq_resp.status_code == 200
    assert len(dq_resp.json()["data_dictionary"]) == 31

    mp_resp = client.get("/api/financial-capability/model-performance")
    assert mp_resp.status_code == 200
    assert mp_resp.json()["class_names"] == ["Low", "Medium", "High"]


def test_assess_endpoint_returns_prediction_shap_capability_and_resilience(
    client: _SyncASGIClient,
) -> None:
    resp = client.post("/api/financial-capability/assess", json={"response": EXAMPLE_RESPONSE})
    assert resp.status_code == 200
    data = resp.json()

    assert data["prediction"]["predicted_class"] in ("Low", "Medium", "High")
    assert abs(sum(data["prediction"]["probabilities"].values()) - 1.0) < 1e-4
    assert len(data["gaps"]) == 4
    assert isinstance(data["strengths"], dict)
    assert len(data["strengths"]) == 4
    assert isinstance(data["resilience"], list)
    assert len(data["resilience"]) == 6
    assert isinstance(data["guidance"], dict)
    assert isinstance(data["questions"], list)
    assert len(data["local_explanation"]["table"]) > 0
    assert len(data["local_explanation"]["narrative"]) > 0
    assert len(data["global_importance"]) > 0


def test_assess_endpoint_handles_missing_and_rejects_invalid_inputs(
    client: _SyncASGIClient,
) -> None:
    partial_resp = client.post(
        "/api/financial-capability/assess",
        json={"response": {"SAVEHABIT": 4, "MANAGE1_1": None}},
    )
    assert partial_resp.status_code == 200
    assert len(partial_resp.json()["resilience"]) == 6

    bad_resp = client.post(
        "/api/financial-capability/assess",
        json={"response": {"FWBscore": 75}},
    )
    assert bad_resp.status_code == 422


def test_what_if_endpoint_valid_and_invalid_changes(client: _SyncASGIClient) -> None:
    ok_resp = client.post(
        "/api/financial-capability/what-if",
        json={"response": EXAMPLE_RESPONSE, "changes": {"SAVEHABIT": 6}},
    )
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body["original"]["predicted_class"] in ("Low", "Medium", "High")
    assert body["what_if"]["predicted_class"] in ("Low", "Medium", "High")
    assert "probability_change" in body

    bad_resp = client.post(
        "/api/financial-capability/what-if",
        json={"response": EXAMPLE_RESPONSE, "changes": {"agecat": 5}},
    )
    assert bad_resp.status_code == 422


def test_export_pdf_and_txt_endpoints(client: _SyncASGIClient) -> None:
    pdf_resp = client.post(
        "/api/financial-capability/export/pdf",
        json={"response": EXAMPLE_RESPONSE},
    )
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"].startswith("application/pdf")
    assert pdf_resp.content.startswith(b"%PDF-")
    assert len(pdf_resp.content) > 1000

    txt_resp = client.post(
        "/api/financial-capability/export/txt",
        json={"response": EXAMPLE_RESPONSE},
    )
    assert txt_resp.status_code == 200
    assert txt_resp.headers["content-type"].startswith("text/plain")
    txt_body = txt_resp.text
    assert "FINANCIAL WELL-BEING" in txt_body.upper()
    assert "DISCLAIMER" in txt_body.upper()

    bad_pdf = client.post(
        "/api/financial-capability/export/pdf",
        json={"response": {"FWBscore": 80}},
    )
    assert bad_pdf.status_code == 422


def test_integrated_pdf_export_endpoint(client: _SyncASGIClient) -> None:
    resp = client.post(
        "/api/integrated/export/pdf",
        json={
            "applicant_reference": "APP-2026-0418",
            "applicant_name": "Kasun Perera",
            "officer_name": "Senior Credit Officer",
            "credit_risk": {"riskCategory": "Low Risk", "probability": 0.08},
            "financial_inclusion": {
                "profileName": "Digitally Active Saver",
                "clusterId": 2,
                "suggestedActionsCount": 1,
            },
            "financial_wellbeing": {
                "predictedClass": "High",
                "confidence": 0.78,
                "gapCount": 0,
            },
            "affordability": {
                "monthlyInstallment": "LKR 45,000",
                "totalRepayment": "LKR 2,700,000",
                "dtiPercent": "22.5",
                "disposableIncome": "LKR 120,000",
            },
            "cross_findings": [
                {
                    "priority": "Supporting",
                    "source": "Component 01 · Credit Risk",
                    "title": "Low Risk",
                    "detail": "Within threshold.",
                }
            ],
            "decision_status": "Approve",
            "decision_reason": "Strong repayment capacity",
        },
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/pdf")
    assert resp.content.startswith(b"%PDF-")
    assert len(resp.content) > 1000
