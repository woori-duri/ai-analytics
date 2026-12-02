# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 로컬 가상 데이터 시연 프록시의 무인증 연결·예측 기본값·실패 처리 동작을 검증한다.
"""GPU와 네트워크를 사용하지 않는 시연 프록시 검증."""

import asyncio
import json
import os
import unittest
from unittest.mock import Mock, patch

import requests
from fastapi import HTTPException, Request

from analytics.api.demo_proxy import QueryRequest, create_app, demo_settings, prepare_demo_question


def local_request(*, origin=True):
    headers = [(b"host", b"localhost:8443")]
    if origin:
        headers.append((b"origin", b"http://localhost:8443"))
    scope = {"type": "http", "method": "POST", "path": "/ai-analytics/query",
             "headers": headers, "client": ("127.0.0.1", 12345),
             "server": ("127.0.0.1", 8021), "scheme": "http"}
    return Request(scope)


class DemoProxyTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {
            "AI_DEMO_ENABLED": "1", "AI_DEMO_VIRTUAL_DATA": "1",
            "AI_DEMO_ORIGIN": "http://localhost:8443",
            "AI_DEMO_LLM_BASE_URL": "http://127.0.0.1:18000"})
        self.env.start()
        self.app = create_app()

    def tearDown(self):
        self.env.stop()

    def endpoint(self, path):
        return next(route.endpoint for route in self.app.routes
                    if route.path == path and "POST" in route.methods)

    def test_demo_must_be_explicitly_enabled(self):
        with patch.dict(os.environ, {"AI_DEMO_ENABLED": "0"}):
            with self.assertRaises(HTTPException) as error:
                demo_settings()
        self.assertEqual(error.exception.status_code, 503)
        with patch.dict(os.environ, {"AI_DEMO_VIRTUAL_DATA": "0"}):
            with self.assertRaises(HTTPException) as error:
                demo_settings()
        self.assertEqual(error.exception.status_code, 503)

    def test_query_requires_local_origin_but_no_session(self):
        endpoint = self.endpoint("/ai-analytics/query")
        with self.assertRaises(HTTPException) as error:
            asyncio.run(endpoint(local_request(origin=False),
                                 QueryRequest(question="결제 추이")))
        self.assertEqual(error.exception.status_code, 403)

    def test_query_forwards_without_auth_headers(self):
        response = Mock(status_code=200)
        response.json.return_value = {"request_id": "mock-id", "status": "success",
                                      "intent": "tool_call", "answer": "조회됨", "insights": [],
                                      "kpis": [], "visualizations": [], "tables": [],
                                      "analysis": {}, "metadata": {}}
        with patch("analytics.api.demo_proxy.requests.post", return_value=response) as upstream:
            result = asyncio.run(self.endpoint("/ai-analytics/query")(
                local_request(), QueryRequest(question="전체 결제 추이")))
        self.assertEqual(result.status_code, 200)
        args, kwargs = upstream.call_args
        self.assertTrue(args[0].endswith("/ai/demo/query"))
        self.assertEqual(kwargs["json"], {"question": "전체 결제 추이"})
        self.assertNotIn("headers", kwargs)

    def test_forecast_uses_saved_dates_and_supported_default(self):
        metadata = {"training_start_date": "2026-06-01", "training_end_date": "2026-11-30"}
        with patch("analytics.api.demo_proxy.Path.read_text", return_value=json.dumps(metadata)):
            question = prepare_demo_question("다음 달 결제액을 예측해줘")
        self.assertIn("2026-06-01", question)
        self.assertIn("2026-11-30", question)
        self.assertIn("향후 30일", question)

    def test_upstream_failure_does_not_fall_back_to_mock(self):
        with patch("analytics.api.demo_proxy.requests.post", side_effect=requests.ConnectionError):
            with self.assertRaises(HTTPException) as error:
                asyncio.run(self.endpoint("/ai-analytics/query")(
                    local_request(), QueryRequest(question="결제 추이")))
        self.assertEqual(error.exception.status_code, 502)


if __name__ == "__main__":
    unittest.main()
