# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 서명된 은행 관리자 요청만 받아 로컬 LLM과 읽기 전용 분석 API의 검증된 결과를 반환한다.
"""기존 분석 서비스와 분리된 멘토링용 LLM 추론 앱."""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import hashlib
import hmac
import json
import logging
import os
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
from uuid import uuid4

import requests
from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from analytics.llm.analysis_bridge import (AnalysisFailure, PATHS,
                                           analytics_base_url, available_period,
                                           fetch_analysis, render_analysis)
from analytics.llm.contracts import ContractError, parse_response, validate_tool
from analytics.llm.inference import ModelService

LOG = logging.getLogger(__name__)


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 실제 모델 로딩·추론이 진행 중인 동안 단계별 경과 시간만 주기적으로 기록한다.
async def run_with_status(stage: str, request_id: str, function, *args, **kwargs):
    started = time.perf_counter()
    LOG.info("request_id=%s stage=%s state=started elapsed_s=0", request_id, stage)
    task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    while True:
        done, _ = await asyncio.wait({task}, timeout=10)
        elapsed = round(time.perf_counter() - started, 1)
        if done:
            try:
                result = await task
            except Exception:
                LOG.error("request_id=%s stage=%s state=failed elapsed_s=%s", request_id, stage, elapsed)
                raise
            LOG.info("request_id=%s stage=%s state=complete elapsed_s=%s", request_id, stage, elapsed)
            return result
        LOG.info("request_id=%s stage=%s state=running elapsed_s=%s", request_id, stage, elapsed)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 인증 프록시가 서명한 짧은 수명의 관리자 권한과 조회 범위를 검증한다.
def verify_assertion(assertion: str | None, signature: str | None) -> dict:
    key = os.getenv("AI_AUTH_SHARED_KEY", "")
    if not key or not assertion or not signature:
        raise HTTPException(403, "은행 관리자 인증이 필요합니다.")
    expected = hmac.new(key.encode(), assertion.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, signature):
        raise HTTPException(403, "은행 관리자 인증이 유효하지 않습니다.")
    try:
        claim = json.loads(base64.urlsafe_b64decode(assertion + "=" * (-len(assertion) % 4)))
    except (ValueError, UnicodeDecodeError):
        raise HTTPException(403, "은행 관리자 인증이 유효하지 않습니다.") from None
    now = time.time()
    if (not isinstance(claim, dict) or claim.get("role") != "BANK_OPERATOR"
            or type(claim.get("exp")) is not int or not now < claim["exp"] <= now + 300
            or type(claim.get("sub")) is not str or not claim["sub"]
            or type(claim.get("scope_all")) is not bool
            or not isinstance(claim.get("platform_ids"), list)
            or not all(type(x) is str and x for x in claim["platform_ids"])):
        raise HTTPException(403, "은행 관리자 인증이 유효하지 않습니다.")
    return claim


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 서명된 데이터 범위를 실제 도구 인자와 비교해 범위 밖 조회를 막는다.
def authorized(claim: dict, arguments: dict) -> bool:
    if claim["scope_all"]:
        return True
    platform = arguments.get("platform_id")
    return type(platform) is str and platform in claim["platform_ids"]


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 명시적 7·30일 예측 요청에만 저장 모델의 확인된 학습 기간을 재추론 문맥으로 제공한다.
def forecast_retry_question(question: str) -> str | None:
    horizons = set(re.findall(r"(?<!\d)(7|30)\s*일", question))
    if ("예측" not in question or re.search(r"\d{4}-\d{2}-\d{2}", question)
            or len(horizons) != 1):
        return None
    start = os.getenv("AI_FORECAST_TRAINING_START_DATE", "")
    end = os.getenv("AI_FORECAST_TRAINING_END_DATE", "")
    if not start or not end:
        metadata_path = Path(__file__).resolve().parents[3] / 'artifacts' / 'models' / 'metadata.json'
        try:
            metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
            start, end = metadata['training_start_date'], metadata['training_end_date']
        except (OSError, KeyError, ValueError):
            return None
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", start) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", end):
        return None
    try:
        if date.fromisoformat(start) > date.fromisoformat(end):
            return None
    except ValueError:
        return None
    horizon = next(iter(horizons))
    return (question + "\n저장된 예측 모델의 학습 기준 기간은 " + start + "부터 " + end
            + "까지입니다. 전체 산업은 업종 필터가 없는 전체를 뜻합니다. "
            + "이 학습 기준 기간을 사용해 향후 " + horizon + "일 일별 예측을 조회해 주세요.")


# 담당자: AI analytics | 날짜: 2026-12-02 | 기능: 상대 기간을 서울 날짜에 고정합니다.
def requested_period(question: str) -> tuple[str, str, str] | None:
    today = datetime.now(ZoneInfo('Asia/Seoul')).date()
    if re.search(r'\d{4}\s*년\s*\d{1,2}\s*월\s*\d{1,2}\s*일|\d{4}-\d{2}-\d{2}', question):
        return None
    month = re.search(r'(?<!\d)(\d{1,2})\s*월', question)
    if month and int(month.group(1)) in range(1, 13):
        start = date(today.year, int(month.group(1)), 1)
        end = date(start.year + (start.month == 12), start.month % 12 + 1, 1) - timedelta(days=1)
        return start.isoformat(), end.isoformat(), '연도 미지정 월은 서울 현재 연도를 사용했습니다.'
    if '지난달' in question:
        end = today.replace(day=1) - timedelta(days=1)
        start = end.replace(day=1)
    elif '이번 달' in question or '이번달' in question:
        start, end = today.replace(day=1), today
    else:
        days = 7 if re.search(r'최근\s*7\s*일', question) else 30
        start, end = today - timedelta(days=days - 1), today
    return start.isoformat(), end.isoformat(), '상대 기간은 서울 현재 날짜를 기준으로 계산했습니다.'


def response_body(request_id: str, status: str, intent: str | None, answer: str,
                  *, tool=None, arguments=None, validated=False, execution_status="not_required",
                  source="NONE", model_version=None, latency_ms=0, warnings=None,
                  rendered=None) -> dict:
    rendered = rendered or {}
    return {"request_id": request_id, "status": status, "intent": intent, "answer": answer,
            "insights": rendered.get("insights", []), "kpis": rendered.get("kpis", []),
            "visualizations": rendered.get("visualizations", []), "tables": rendered.get("tables", []),
            "analysis": {"tool": tool, "arguments": arguments or {}, "validated": validated,
                         "execution_status": execution_status},
            "metadata": {"inference_source": "LOCAL_MODEL", "data_source": source,
                         "model": "Qwen3-1.7B", "model_version": model_version,
                         "latency_ms": latency_ms, "warnings": warnings or []}}


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 모델 수명과 단일 GPU 추론 잠금을 관리하고 검증된 조회만 별도 분석 API에 전달한다.
def create_app(service: ModelService | None = None, *, load_on_startup: bool = True) -> FastAPI:
    model_service = service or ModelService()
    inference_lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(_server):
        if load_on_startup:
            async def load_background():
                try:
                    await run_with_status("model_load", "startup", model_service.load)
                except Exception:
                    LOG.error("stage=model_load status=failed")
            _server.state.model_task = asyncio.create_task(load_background())
        yield

    server = FastAPI(title="우리두리정산 LLM inference MVP", lifespan=lifespan)

    @server.get("/health")
    async def health():
        connection = "not_configured"
        try:
            base = analytics_base_url()
            result = await asyncio.to_thread(requests.get, base + "/health", timeout=1,
                                             allow_redirects=False)
            connection = "ready" if result.status_code == 200 else "unavailable"
        except (AnalysisFailure, requests.RequestException):
            connection = "unavailable"
        return {"model_status": model_service.status, "analytics_connection": connection}

    @server.post("/api/v1/analytics/ai/query")
    @server.post("/api/v1/analytics/ai/demo/query")
    async def query(request: Request, body: QueryRequest, x_ai_assertion: str | None = Header(None),
                    x_ai_signature: str | None = Header(None)):
        if request.url.path == "/api/v1/analytics/ai/demo/query":
            if (os.getenv("AI_DEMO_ENABLED") != "1" or os.getenv("AI_DEMO_VIRTUAL_DATA") != "1"
                    or request.client is None or request.client.host not in {"127.0.0.1", "::1"}):
                raise HTTPException(403, "로컬 가상 데이터 시연에서만 사용할 수 있습니다.")
            claim = {"scope_all": True}
        else:
            claim = verify_assertion(x_ai_assertion, x_ai_signature)
        request_id, started = str(uuid4()), time.perf_counter()
        tool, arguments, intent, validated = None, {}, None, False
        status, answer, execution_status, source, rendered, warnings = "", "", "not_required", "NONE", None, []
        LOG.info("request_id=%s stage=received", request_id)
        if model_service.status != "ready":
            status = "model_loading" if model_service.status == "loading" else "inference_failed"
            answer = "모델을 준비 중입니다." if status == "model_loading" else "모델을 불러오지 못했습니다."
            execution_status = "not_executed"
        else:
            try:
                async with inference_lock:
                    LOG.info("request_id=%s stage=inference", request_id)
                    raw = await run_with_status("inference", request_id, model_service.generate,
                                                body.question)
                try:
                    parsed = parse_response(raw)
                except ContractError:
                    period_hint = requested_period(body.question)
                    candidate = json.loads(raw) if period_hint else None
                    dated = {'summary','payments','settlements','deposits','payment_methods',
                             'industries','platforms','merchants','breakdown','anomalies'}
                    if (not isinstance(candidate, dict) or candidate.get('tool') not in dated
                            or not isinstance(candidate.get('arguments'), dict)
                            or not ({'start_date', 'end_date'} & set(candidate['arguments']))):
                        raise
                    candidate['arguments'] = {**candidate['arguments'], 'start_date':period_hint[0],
                                              'end_date':period_hint[1]}
                    parsed = parse_response(candidate)
                LOG.info("request_id=%s stage=parsed intent=%s tool=%s", request_id,
                         parsed["intent"], parsed.get("tool"))
                retry_question = (forecast_retry_question(body.question)
                                  if parsed["intent"] in {"clarify", "unsupported"} else None)
                if retry_question:
                    async with inference_lock:
                        candidate = await run_with_status("forecast_retry", request_id,
                                                          model_service.generate, retry_question)
                    try:
                        retried = parse_response(candidate)
                    except ContractError:
                        retried = None
                    if retried and retried["intent"] == "tool_call" and retried["tool"] == "forecast":
                        parsed = retried
                        LOG.info("request_id=%s stage=forecast_retry selected_tool=forecast", request_id)
                intent = parsed["intent"]
                tool, arguments = parsed.get("tool"), parsed.get("arguments", {})
                period = requested_period(body.question)
                dated_tools = {'summary','payments','settlements','deposits','payment_methods',
                               'industries','platforms','merchants','breakdown','anomalies'}
                if intent == 'tool_call' and period and tool in dated_tools:
                    arguments = validate_tool(tool, {**arguments, 'start_date':period[0],
                                                     'end_date':period[1]})
                    warnings.append(period[2])
                validated = True
                if intent == "clarify":
                    status, answer = "needs_clarification", parsed.get("message") or "분석 조건을 더 알려주세요."
                elif intent == "unsupported":
                    status, answer = "unsupported", parsed.get("message") or "현재 지원하지 않는 요청입니다."
                elif intent == "explain":
                    status, answer = "success", parsed["answer"]
                elif tool not in PATHS:
                    status, answer, execution_status = "unsupported", "이 분석은 아직 실제 조회에 연결되지 않았습니다.", "unsupported"
                elif not authorized(claim, arguments):
                    status, answer, execution_status = "forbidden", "요청한 데이터 범위에 대한 권한이 없습니다.", "forbidden"
                else:
                    LOG.info("request_id=%s stage=analysis", request_id)
                    payload = await asyncio.to_thread(fetch_analysis, tool, arguments)
                    rendered = render_analysis(tool, payload)
                    status, answer, execution_status, source = "success", rendered["answer"], "success", "REAL_ANALYTICS_API"
                    warnings.extend(rendered["warnings"])
            except ContractError:
                status, answer, execution_status = "validation_failed", "분석 요청 형식을 검증하지 못했습니다.", "not_executed"
                validated = False
            except AnalysisFailure as exc:
                status, answer, execution_status = exc.status, str(exc), exc.execution_status
                if status == 'insufficient_data':
                    coverage = await asyncio.to_thread(available_period)
                    if coverage:
                        answer += ' ' + coverage
            except Exception:
                LOG.error("request_id=%s stage=failed", request_id)
                status, answer, execution_status = "inference_failed", "모델 추론에 실패했습니다.", "not_executed"
        elapsed = int((time.perf_counter() - started) * 1000)
        LOG.info("request_id=%s stage=complete status=%s elapsed_ms=%s", request_id, status, elapsed)
        return response_body(request_id, status, intent, answer, tool=tool, arguments=arguments,
                             validated=validated, execution_status=execution_status, source=source,
                             model_version=model_service.model_version, latency_ms=elapsed,
                             warnings=warnings, rendered=rendered)

    return server


app = create_app()
