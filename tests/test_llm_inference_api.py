# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: GPU 없이 서명 인증과 LLM 추론 API의 검증·조회·응답 분기를 확인한다.
"""별도 추론 앱의 표준 라이브러리 기반 단위 검증."""

import asyncio
import base64
import hashlib
import hmac
import json
import os
import time
import unittest
from unittest.mock import patch

from fastapi import HTTPException, Request

from analytics.api.llm_app import QueryRequest, create_app, verify_assertion
from analytics.llm.analysis_bridge import fetch_analysis, render_analysis


class FakeService:
    status = "ready"
    model_version = "v2-test"

    def __init__(self, output):
        self.output = output

    def generate(self, question):
        return json.dumps(self.output, ensure_ascii=False)


class SequentialService(FakeService):
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.questions = []

    def generate(self, question):
        self.questions.append(question)
        return json.dumps(next(self.outputs), ensure_ascii=False)


def signed_headers(scope_all=True):
    claim = {"sub": "test-bank-operator", "role": "BANK_OPERATOR", "exp": int(time.time()) + 60,
             "scope_all": scope_all, "platform_ids": ["P1"]}
    assertion = base64.urlsafe_b64encode(json.dumps(claim).encode()).decode().rstrip("=")
    signature = hmac.new(b"test-only-secret", assertion.encode(), hashlib.sha256).hexdigest()
    return assertion, signature


def local_request(path="/api/v1/analytics/ai/query"):
    return Request({"type": "http", "method": "POST", "path": path, "headers": [],
                    "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 8010),
                    "scheme": "http"})


def run_query(output, *, scope_all=True):
    app = create_app(FakeService(output), load_on_startup=False)
    endpoint = next(route.endpoint for route in app.routes if route.path.endswith("/ai/query"))
    assertion, signature = signed_headers(scope_all)
    return asyncio.run(endpoint(local_request(), QueryRequest(question="2026년 결제 요약"),
                                assertion, signature))


class InferenceApiTests(unittest.TestCase):
    def setUp(self):
        self.auth = patch.dict(os.environ, {"AI_AUTH_SHARED_KEY": "test-only-secret",
                                         "AI_ANALYTICS_API_BASE_URL": "http://127.0.0.1:8000"})
        self.auth.start()

    def tearDown(self):
        self.auth.stop()

    def test_signature_and_role_required(self):
        assertion, signature = signed_headers()
        self.assertEqual(verify_assertion(assertion, signature)["role"], "BANK_OPERATOR")
        with self.assertRaises(HTTPException):
            verify_assertion(assertion, "0" * 64)

    def test_summary_success_uses_api_values(self):
        output = {"intent": "tool_call", "tool": "summary",
                  "arguments": {"start_date": "2026-11-01", "end_date": "2026-11-30"}}
        payload = {"sales": {"gross_sales": 100, "transaction_count": 2, "net_sales": 80},
                   "settlements": {"paid_amount": 70, "held_amount": None}}
        with patch("analytics.api.llm_app.fetch_analysis", return_value=payload) as fetch:
            result = run_query(output)
        self.assertEqual(result["status"], "success")
        self.assertTrue(result["analysis"]["validated"])
        self.assertEqual(result["analysis"]["execution_status"], "success")
        self.assertEqual(result["metadata"]["data_source"], "REAL_ANALYTICS_API")
        self.assertEqual([k["value"] for k in result["kpis"]], [100, 80, 2, None, None, 70, None])
        fetch.assert_called_once()

    def test_invalid_schema_never_executes(self):
        with patch("analytics.api.llm_app.fetch_analysis") as fetch:
            result = run_query({"intent": "tool_call", "tool": "summary", "arguments": {}})
        self.assertEqual(result["status"], "validation_failed")
        fetch.assert_not_called()

    def test_cluster_tool_executes_saved_result(self):
        output = {"intent": "tool_call", "tool": "payment_clusters", "arguments": {}}
        with patch("analytics.api.llm_app.fetch_analysis", return_value={"items": [
                {"cluster_id": 0, "count": 2, "insight": "saved cluster"}]}) as fetch:
            result = run_query(output)
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["analysis"]["execution_status"], "success")
        fetch.assert_called_once_with("payment_clusters", {})

    def test_platform_scope_never_executes_unfiltered_query(self):
        output = {"intent": "tool_call", "tool": "summary",
                  "arguments": {"start_date": "2026-11-01", "end_date": "2026-11-30"}}
        with patch("analytics.api.llm_app.fetch_analysis") as fetch:
            result = run_query(output, scope_all=False)
        self.assertEqual(result["status"], "forbidden")
        fetch.assert_not_called()

    def test_local_virtual_demo_allows_aggregate_without_signature(self):
        output = {"intent": "tool_call", "tool": "summary",
                  "arguments": {"start_date": "2026-11-01", "end_date": "2026-11-30"}}
        app = create_app(FakeService(output), load_on_startup=False)
        endpoint = next(route.endpoint for route in app.routes if route.path.endswith("/ai/demo/query"))
        payload = {"sales": {"gross_sales": 100, "transaction_count": 2, "net_sales": 80},
                   "settlements": {"paid_amount": 70, "held_amount": 0}}
        with patch.dict(os.environ, {"AI_DEMO_ENABLED": "1", "AI_DEMO_VIRTUAL_DATA": "1"}), \
                patch("analytics.api.llm_app.fetch_analysis", return_value=payload):
            result = asyncio.run(endpoint(local_request("/api/v1/analytics/ai/demo/query"),
                                          QueryRequest(question="전체 결제 요약"), None, None))
        self.assertEqual(result["analysis"]["execution_status"], "success")
        with patch.dict(os.environ, {"AI_DEMO_ENABLED": "0", "AI_DEMO_VIRTUAL_DATA": "1"}):
            with self.assertRaises(HTTPException):
                asyncio.run(endpoint(local_request("/api/v1/analytics/ai/demo/query"),
                                     QueryRequest(question="전체 결제 요약"), None, None))

    def test_chart_preserves_null_and_zero(self):
        result = render_analysis("payments", {"items": [{"period": "2026-11-01", "gross_sales": 0,
                                                           "transaction_count": None}]})
        self.assertEqual(result["visualizations"][0]["data"][0]["gross_sales"], 0)
        self.assertIsNone(result["visualizations"][1]["data"][0]["transaction_count"])

    def test_bridge_uses_fixed_read_only_path(self):
        client = unittest.mock.Mock()
        client.get.return_value.status_code = 200
        client.get.return_value.json.return_value = {"items": []}
        args = {"start_date": "2026-11-01", "end_date": "2026-11-30"}
        self.assertEqual(fetch_analysis("payments", args, session=client), {"items": []})
        client.get.assert_called_once_with(
            "http://127.0.0.1:8000/api/v1/analytics/payments", params=args,
            timeout=15.0, allow_redirects=False)

    def test_forecast_retry_uses_saved_training_period_and_real_api_result(self):
        service = SequentialService([
            {"intent": "unsupported", "message": "학습 기간이 없습니다."},
            {"intent": "tool_call", "tool": "forecast", "arguments": {
                "start_date": "2026-06-01", "end_date": "2026-11-30",
                "metric": "GROSS_SALES", "horizon_days": 7}},
        ])
        app = create_app(service, load_on_startup=False)
        endpoint = next(route.endpoint for route in app.routes if route.path.endswith("/ai/query"))
        assertion, signature = signed_headers()
        payload = {"metric": "GROSS_SALES", "items": [
            {"date": "2026-12-01", "predicted_value": 1234.0}]}
        with patch.dict(os.environ, {"AI_FORECAST_TRAINING_START_DATE": "2026-06-01",
                                         "AI_FORECAST_TRAINING_END_DATE": "2026-11-30"}), \
                patch("analytics.api.llm_app.fetch_analysis", return_value=payload) as fetch:
            result = asyncio.run(endpoint(local_request(), QueryRequest(
                question="전체 산업의 향후 7일간 총 결제금액을 일별로 예측해 줘"), assertion, signature))
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["visualizations"][0]["data"][0]["predicted_value"], 1234.0)
        self.assertIn("2026-11-30", service.questions[1])
        fetch.assert_called_once()

    def test_next_month_without_supported_horizon_stays_clarification(self):
        service = SequentialService([{"intent": "clarify", "missing": ["horizon_days"]}])
        app = create_app(service, load_on_startup=False)
        endpoint = next(route.endpoint for route in app.routes if route.path.endswith("/ai/query"))
        assertion, signature = signed_headers()
        with patch("analytics.api.llm_app.fetch_analysis") as fetch:
            result = asyncio.run(endpoint(local_request(), QueryRequest(question="다음 달 결제액을 예측해줘"),
                                          assertion, signature))
        self.assertEqual(result["status"], "needs_clarification")
        self.assertEqual(len(service.questions), 1)
        fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
