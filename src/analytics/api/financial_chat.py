# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 인가된 금융 질문의 조회 기간을 정하고 현재 질문의 대상 선별과 이전 대화의 대상 참조를 구분한다.
# 담당자: 최윤하 | 날짜: 2026-12-10 | 기능: 원격 Planner를 우선 사용하고 추천 질문은 연결 실패 시 로컬 계획으로 실행한다.
# 담당자: 최윤하 | 날짜: 2026-12-10 | 기능: 대체 계획 사용 여부를 채팅 응답 메타데이터에 반환한다.
from datetime import UTC, datetime, timedelta
import os
from time import perf_counter
from typing import Annotated

import pandas as pd
from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, StringConstraints

from analytics.api.reports import Access, Period, default_report_period, filters, latest_observation, report_cursor, select
from analytics.etl import SEOUL_OFFSET
from analytics.financial_agent import (
    RemotePlanner, build_agent, build_entity_guard, grounded_calls, is_preset_question, selection_link,
)
from analytics.financial_contract import AnalysisPlan, validate_call
from analytics.financial_context import follow_up, next_context, planner_industry_map, read_context, write_context
from analytics.financial_response import present, response, safe_json
from analytics.financial_tools import registry

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    context_token: Annotated[str, StringConstraints(min_length=1, max_length=16384)] | None = None


# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 완료 관측일과 리포트 기본 기간, 인가 범위의 식별자를 정보계에서 조회한다.
def observation(scope):
    where = filters(scope)
    yesterday = (datetime.now(UTC) + SEOUL_OFFSET).date() - timedelta(days=1)
    with report_cursor() as cursor:
        as_of = latest_observation(cursor, where)["latest_observed_date"]
        default_period = default_report_period(cursor, where, as_of)
        if as_of is None:
            as_of = select(cursor, "analytics_payment", "MAX(payment_date) AS last_payment",
                           where, "payment_date <= %s", (yesterday,))[0]["last_payment"]
        if as_of is None:
            return None, [], {}, None
        if default_period:
            as_of = max(as_of, default_period.end_date)
        entities = select(cursor, "analytics_payment", "DISTINCT industry, platform_id, merchant_id",
                          where, "payment_date <= %s", (as_of,))
        entities += select(cursor, "analytics_merchant_daily", "DISTINCT industry, platform_id, merchant_id",
                           where, "stat_date <= %s", (as_of,))
    codes = {row["industry"] for row in entities if row["industry"]}
    industry_map = {code: code for code in sorted(codes)}
    if codes:
        try:
            with report_cursor() as cursor:
                placeholders = ", ".join(["%s"] * len(codes))
                cursor.execute(
                    f"SELECT industry_code, industry_name FROM bank_settlement_db.industry "
                    f"WHERE industry_code IN ({placeholders})", tuple(sorted(codes)),
                )
                industry_map.update({row["industry_code"]: row["industry_name"] for row in cursor.fetchall()})
        except HTTPException:
            # 정보계 전용 계정은 코드만 조회할 수 있다.
            pass
    return as_of, entities, industry_map, default_period


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 인증된 문맥을 검증하고 현재 질문의 선별 조건 및 다음 대화 토큰을 처리한다.
@router.post("/chat")
def chat(
    request: ChatRequest,
    scope: Access,
    http_request: Request,
    user: Annotated[str | None, Header(alias="X-Analytics-User", min_length=1, max_length=128)] = None,
):
    started = perf_counter()
    observation_ms = None

    def to_http(payload, status_code=200, graph=None):
        graph = graph or {}
        payload["metadata"]["timings_ms"] = {
            "observation": observation_ms,
            "planner": round(graph["planner_ms"], 2) if "planner_ms" in graph else None,
            "tools": round(graph["tools_ms"], 2) if "tools_ms" in graph else None,
            "answer": round(graph["answer_ms"], 2) if "answer_ms" in graph else None,
            "fastapi_total": round((perf_counter() - started) * 1000, 2),
        }
        return JSONResponse(payload, status_code=status_code, headers={"Cache-Control": "private, no-store"})

    context = None
    role = http_request.headers.get("X-Analytics-Role", "")
    signing_key = os.getenv("ANALYTICS_INTERNAL_KEY")
    if request.context_token:
        if not user or not signing_key:
            return to_http(response("error", "대화 문맥에는 인증된 사용자 정보가 필요합니다."), status_code=400)
        context = read_context(request.context_token, signing_key, user, role, scope)
        if context is None:
            return to_http(response("clarify", "대화 문맥이 만료되었거나 유효하지 않습니다. 새 분석을 시작해 주세요."), status_code=409)
    preset = is_preset_question(request.question)
    link = selection_link(request.question)
    if user and not preset and context is None and not link:
        continued = follow_up(request.question, None)
        if continued.message:
            return to_http(response("clarify", continued.message))

    try:
        as_of, entities, industry_map, default_period = observation(scope)
        observation_ms = round((perf_counter() - started) * 1000, 2)
    except HTTPException as error:
        if error.status_code != 503:
            raise
        observation_ms = round((perf_counter() - started) * 1000, 2)
        return to_http(response("error", "정보계 데이터베이스를 조회할 수 없습니다."), status_code=503)
    if as_of is None:
        return to_http(response("no_data", "정보계에서 조회 가능한 결제 데이터가 없습니다."))
    url = os.getenv("ANALYTICS_PLANNER_URL", "http://127.0.0.1:18001")
    key = os.getenv("ANALYTICS_PLANNER_KEY")
    if not preset and (not url or not key):
        return to_http(
            response("error", "금융 AI Planner 설정을 확인해 주세요.", as_of.isoformat()), status_code=503,
        )

    def check_scope(tool, arguments):
        selected = arguments.get("filters", arguments)
        period = Period.model_validate({
            "start_date": as_of, "end_date": as_of, **selected,
        })
        if period.merchant_id and not (scope.platform_id or period.platform_id):
            raise ValueError("입점사 분석에는 플랫폼 코드가 필요합니다.")
        if selected.get("origin_date") and int(selected["origin_date"][:4]) < 1700:
            raise ValueError("예측 기준일을 확인하세요.")
        if scope.merchant_id and tool in ("forecast_transactions", "detect_anomalies"):
            raise ValueError("플랫폼 단위 분석은 은행 또는 플랫폼 사용자에게만 제공됩니다.")
        filters(scope, period)

    frame = pd.DataFrame(entities, columns=["industry", "platform_id", "merchant_id"])
    entity_guard = build_entity_guard(frame, industry_map)
    period_for_plan = default_period.model_dump(
        mode="json", include={"start_date", "end_date"},
    ) if default_period else None
    continued = None
    if user and not preset and (context or link):
        context_question = request.question
        explicit_target = any(entity_guard[3](request.question).values())
        if link and not explicit_target:
            try:
                calls = grounded_calls(request.question, as_of, period_for_plan)
            except ValueError:
                calls = None
            if calls and any(call.get("foreach") for call in calls):
                context_question = request.question[:link.end()]
        continued = follow_up(context_question, context, explicit_target=explicit_target)
        if continued.message:
            return to_http(response("clarify", continued.message, as_of.isoformat()))
    if continued and continued.target is not None:
        try:
            entity_guard[1](request.question, [{"arguments": continued.target}])
            filters(scope, Period.model_validate({"start_date": as_of, "end_date": as_of, **continued.target}))
        except (ValueError, HTTPException):
            return to_http(response(
                "clarify", "이전 조회 대상과 현재 조건을 함께 확인할 수 없습니다. 다시 조회할 대상 코드를 알려주세요.",
                as_of.isoformat(),
            ))
    context_resolved = bool(continued and (continued.target is not None or continued.period is not None))
    if continued and continued.period is not None:
        period_for_plan = continued.period
    workflow = build_agent(
        RemotePlanner(url, key, timeout=85) if url and key else None,
        registry(scope, as_of, request.question, forecast_through=default_period.end_date if default_period else None),
        AnalysisPlan.model_validate,
        validate_call, safe_json, present, check_scope=check_scope, entity_guard=entity_guard,
    )
    result = workflow.invoke({
        "question": request.question, "data_as_of": as_of.isoformat(),
        "industry_map": planner_industry_map(industry_map), "default_period": period_for_plan,
        "context_target": continued.target if continued else None,
        "context_resolved": context_resolved,
    })
    payload = result["response"]
    payload["metadata"]["used_local_plan"] = result.get("used_local_plan", False)
    if user and signing_key:
        state = next_context(result, context, continued=continued)
        if state:
            payload["metadata"]["context_token"] = write_context(state, signing_key, user, role, scope)
            ranking = state["ranking"]
            payload["metadata"]["follow_up_ranks"] = [
                index for index, target in enumerate(ranking["targets"], 1)
                if target and ranking.get("period")
            ] if ranking else []
    return to_http(payload, graph=result)
