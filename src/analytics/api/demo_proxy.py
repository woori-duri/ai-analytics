# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 명시적으로 활성화한 로컬 가상 데이터 시연에서만 세션을 확인하고 LLM 요청에 서버 측 서명을 붙인다.
"""운영 인증을 대체하지 않는 루프백 전용 멘토링 프록시."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import time
from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from analytics.api.llm_app import QueryRequest, run_with_status

LOG = logging.getLogger(__name__)
COOKIE = "ai_demo_session"
SESSION_SECONDS = 7200
PREFIX = "/ai-analytics"


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 시연 활성화와 가상 데이터 확인 표시, 루프백 업스트림과 비밀 설정을 필수로 확인한다.
def demo_settings() -> dict:
    if os.getenv("AI_DEMO_ENABLED") != "1" or os.getenv("AI_DEMO_VIRTUAL_DATA") != "1":
        raise HTTPException(503, "로컬 가상 데이터 시연이 활성화되지 않았습니다.")
    key = os.getenv("AI_AUTH_SHARED_KEY", "")
    session_key = os.getenv("AI_DEMO_SESSION_KEY", "")
    login_code = os.getenv("AI_DEMO_LOGIN_CODE", "")
    origin = os.getenv("AI_DEMO_ORIGIN", "")
    upstream = os.getenv("AI_DEMO_LLM_BASE_URL", "")
    origin_url, upstream_url = urlparse(origin), urlparse(upstream)
    if (origin_url.scheme not in {"http", "https"}
            or origin_url.hostname not in {"localhost", "127.0.0.1"}
            or origin_url.path or origin_url.params or origin_url.query or origin_url.fragment
            or origin_url.username or origin_url.password
            or upstream_url.scheme != "http"
            or upstream_url.hostname not in {"localhost", "127.0.0.1"}
            or upstream_url.path or upstream_url.params or upstream_url.query or upstream_url.fragment
            or upstream_url.username or upstream_url.password):
        raise HTTPException(503, "시연 연결 주소가 올바르지 않습니다.")
    try:
        if origin_url.port is None or upstream_url.port is None:
            raise ValueError("port required")
    except ValueError:
        raise HTTPException(503, "시연 연결 포트가 올바르지 않습니다.") from None
    return {"key": key, "session_key": session_key, "login_code": login_code,
            "origin": origin, "upstream": upstream.rstrip("/")}


def encode_payload(payload: dict, key: str) -> str:
    body = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode().rstrip("=")
    signature = hmac.new(key.encode(), body.encode(), hashlib.sha256).hexdigest()
    return body + "." + signature


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: HttpOnly 시연 쿠키의 서명과 만료 시간을 검증해 브라우저 세션을 확인한다.
def verify_session(cookie: str | None, key: str) -> None:
    try:
        body, signature = (cookie or "").split(".", 1)
        expected = hmac.new(key.encode(), body.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected):
            raise ValueError("bad signature")
        payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        now = time.time()
        if (not isinstance(payload, dict) or type(payload.get("exp")) is not int
                or not now < payload["exp"] <= now + SESSION_SECONDS
                or type(payload.get("nonce")) is not str):
            raise ValueError("expired")
    except (ValueError, UnicodeDecodeError):
        raise HTTPException(403, "시연 세션 인증이 필요합니다.") from None


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 루프백 접속과 명시된 프론트 출처만 허용해 시연 요청을 로컬 브라우저로 제한한다.
def check_request(request: Request, origin: str | None = None) -> None:
    if request.client is None or request.client.host not in {"127.0.0.1", "::1"}:
        raise HTTPException(403, "로컬 시연 접속만 허용합니다.")
    if origin is not None and request.headers.get("origin") != origin:
        raise HTTPException(403, "시연 프론트 출처가 일치하지 않습니다.")


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 로컬 가상 데이터 시연 세션에 전체 읽기 범위를 부여하고 기존 HMAC 계약대로 서명한다.
def signed_assertion(settings: dict) -> dict:
    claim = {"sub": "local-demo-session", "role": "BANK_OPERATOR",
             "exp": int(time.time()) + 60, "scope_all": True,
             "platform_ids": []}
    assertion = base64.urlsafe_b64encode(json.dumps(claim, separators=(",", ":")).encode()).decode().rstrip("=")
    signature = hmac.new(settings["key"].encode(), assertion.encode(), hashlib.sha256).hexdigest()
    return {"X-AI-Assertion": assertion, "X-AI-Signature": signature}


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 저장 예측 모델의 실제 학습 기간과 지원 기간 기본값을 시연 질문에 제공한다.
def prepare_demo_question(question: str) -> str:
    if "예측" not in question or re.search(r"\d{4}-\d{2}-\d{2}", question):
        return question
    path = Path(__file__).resolve().parents[3] / "artifacts" / "models" / "metadata.json"
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
        start, end = metadata["training_start_date"], metadata["training_end_date"]
        if date.fromisoformat(start) > date.fromisoformat(end):
            raise ValueError("invalid period")
    except (OSError, ValueError, KeyError, TypeError):
        raise HTTPException(503, "저장 예측 모델의 학습 기간을 확인할 수 없습니다.") from None
    horizons = set(re.findall(r"(?<!\d)(7|30)\s*일", question))
    if len(horizons) > 1:
        return question
    horizon = next(iter(horizons)) if horizons else "30" if "다음 달" in question else "7"
    metric = "거래 건수" if "건수" in question else "총결제액"
    if ("다음 달" in question or "전체 산업" in question or "전체 플랫폼" in question) and not (
            "업종별" in question or "플랫폼별" in question or "취소" in question):
        return ("학습 기준 기간 " + start + "부터 " + end + "까지로 전체의 향후 "
                + horizon + "일 " + metric + " 예측을 조회해 줘.")
    month_note = (" 다음 달 표현은 저장 모델의 향후 30일 예측으로 처리합니다."
                  if "다음 달" in question else "")
    return (question + "\n저장 예측 모델의 학습 기준 기간은 " + start + "부터 " + end
            + "까지입니다. 전체 산업과 전체 플랫폼은 필터 없는 전체입니다. "
            + "요청한 지표는 " + metric + "이고 예측 기간은 향후 " + horizon + "일입니다. "
            + month_note)


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 로컬 로그인 화면과 세션 쿠키를 제공하고 질문만 서명된 온프레미스 추론 요청으로 전달한다.
def create_app() -> FastAPI:
    server = FastAPI(title="우리두리정산 local demo proxy", docs_url=None, redoc_url=None)

    @server.get(PREFIX + "/demo/login", response_class=HTMLResponse)
    async def login_page(request: Request):
        demo_settings()
        check_request(request)
        return ("<!doctype html><html lang='ko'><meta charset='utf-8'><title>AI 시연 로그인</title>"
                "<form method='post' action='/ai-analytics/demo/login'>"
                "<label>시연 코드 <input type='password' name='code' required></label>"
                "<button type='submit'>시연 세션 시작</button></form></html>")

    @server.post(PREFIX + "/demo/login")
    async def login(request: Request):
        settings = demo_settings()
        check_request(request, settings["origin"])
        if request.headers.get("content-type", "").split(";", 1)[0] != "application/x-www-form-urlencoded":
            raise HTTPException(415, "시연 로그인 양식이 필요합니다.")
        body = await request.body()
        if len(body) > 4096:
            raise HTTPException(413, "시연 로그인 요청이 너무 큽니다.")
        try:
            code = parse_qs(body.decode(), strict_parsing=True)["code"][0]
        except (UnicodeDecodeError, ValueError, KeyError, IndexError):
            raise HTTPException(403, "시연 코드가 올바르지 않습니다.") from None
        if not hmac.compare_digest(code, settings["login_code"]):
            raise HTTPException(403, "시연 코드가 올바르지 않습니다.")
        cookie = encode_payload({"exp": int(time.time()) + SESSION_SECONDS,
                                 "nonce": secrets.token_urlsafe(16)}, settings["session_key"])
        response = RedirectResponse(PREFIX + "/demo/ready", status_code=303)
        response.set_cookie(COOKIE, cookie, max_age=SESSION_SECONDS, path=PREFIX,
                            httponly=True, secure=settings["origin"].startswith("https://"),
                            samesite="strict")
        LOG.info("stage=demo_login state=complete")
        return response

    @server.get(PREFIX + "/demo/ready", response_class=HTMLResponse)
    async def ready(request: Request):
        settings = demo_settings()
        check_request(request)
        verify_session(request.cookies.get(COOKIE), settings["session_key"])
        return "<!doctype html><html lang='ko'><meta charset='utf-8'><p>시연 세션이 준비되었습니다. AI 금융 분석 탭으로 돌아가세요.</p></html>"

    @server.get(PREFIX + "/health")
    async def health(request: Request):
        settings = demo_settings()
        check_request(request)
        try:
            result = await asyncio.to_thread(requests.get, settings["upstream"] + "/health",
                                             timeout=2, allow_redirects=False)
            if result.status_code != 200:
                return {"proxy": "ready", "llm_connection": "unavailable"}
            payload = result.json()
            return {"proxy": "ready", "llm_connection": "ready",
                    "model_status": payload.get("model_status"),
                    "analytics_connection": payload.get("analytics_connection")}
        except (requests.RequestException, ValueError):
            return {"proxy": "ready", "llm_connection": "unavailable"}

    @server.post(PREFIX + "/query")
    async def query(request: Request, body: QueryRequest):
        settings = demo_settings()
        check_request(request, settings["origin"])
        request_id = str(uuid4())
        try:
            result = await run_with_status(
                "demo_forward", request_id, requests.post,
                settings["upstream"] + "/api/v1/analytics/ai/demo/query",
                json={"question": prepare_demo_question(body.question)},
                timeout=180, allow_redirects=False)
        except requests.RequestException:
            raise HTTPException(502, "온프레미스 추론 서버에 연결하지 못했습니다.") from None
        LOG.info("request_id=%s stage=demo_forward upstream_status=%s",
                 request_id, result.status_code)
        if result.status_code != 200:
            raise HTTPException(result.status_code if result.status_code in {400, 403, 422, 503} else 502,
                                "온프레미스 추론 요청이 실패했습니다.")
        try:
            payload = result.json()
        except ValueError:
            raise HTTPException(502, "추론 서버 응답 형식이 올바르지 않습니다.") from None
        required = {"request_id", "status", "intent", "answer", "insights", "kpis",
                    "visualizations", "tables", "analysis", "metadata"}
        if (not isinstance(payload, dict) or not required <= set(payload)
                or type(payload["status"]) is not str or type(payload["answer"]) is not str
                or not isinstance(payload["analysis"], dict)
                or not isinstance(payload["metadata"], dict)):
            raise HTTPException(502, "추론 서버 응답 계약이 올바르지 않습니다.")
        if "다음 달" in body.question:
            payload["metadata"].setdefault("warnings", []).append(
                "다음 달 요청은 저장 모델의 향후 30일 예측으로 처리했습니다.")
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    return server


app = create_app()
