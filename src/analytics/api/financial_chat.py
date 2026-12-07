# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 인가된 금융 질문을 정보계 분석 그래프에 전달하고 응답의 구간별 시간을 제공한다.
from datetime import UTC, datetime, timedelta
import os
from time import perf_counter
from typing import Annotated

import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, StringConstraints

from analytics.api.reports import Access, Period, filters, latest_observation, report_cursor, select
from analytics.etl import SEOUL_OFFSET
from analytics.financial_agent import RemotePlanner, build_agent, build_entity_guard
from analytics.financial_contract import AnalysisPlan, validate_call
from analytics.financial_response import present, response, safe_json
from analytics.financial_tools import registry

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 해당 범위의 완료 관측일, 식별자 조합과 업종 코드 이름을 정보계에서 조회한다.
def observation(scope):
    where = filters(scope)
    yesterday = (datetime.now(UTC) + SEOUL_OFFSET).date() - timedelta(days=1)
    with report_cursor() as cursor:
        as_of = latest_observation(cursor, where)["latest_observed_date"]
        if as_of is None:
            as_of = select(cursor, "analytics_payment", "MAX(payment_date) AS last_payment",
                           where, "payment_date <= %s", (yesterday,))[0]["last_payment"]
        if as_of is None:
            return None, [], {}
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
    return as_of, entities, industry_map


# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 정보계 조회와 에이전트 구간별 시간을 측정하고 캐시를 금지한다.
@router.post("/chat")
def chat(request: ChatRequest, scope: Access):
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

    try:
        as_of, entities, industry_map = observation(scope)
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
    if not url or not key:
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
    workflow = build_agent(
        RemotePlanner(url, key, timeout=85), registry(scope, as_of, request.question), AnalysisPlan.model_validate,
        validate_call, safe_json, present, check_scope=check_scope, entity_guard=build_entity_guard(frame, industry_map),
    )
    result = workflow.invoke({
        "question": request.question, "data_as_of": as_of.isoformat(), "industry_map": industry_map,
    })
    return to_http(result["response"], graph=result)
