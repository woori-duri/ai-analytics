# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 기존 정확도와 복합 금융 업무를 단계별로 평가하고 정보계 수치 및 후속 대상을 대조한다.
"""Read-only Planner and chat evaluation. Run with --help for available suites."""

import argparse
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
from operator import eq, ge, gt, le, lt
import os
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from analytics.api import financial_chat
from analytics.api.reports import Period, Scope, filters, report_cursor, select, utc_window
from analytics.db import analysis_deadline
from analytics.financial_contract import AnalysisPlan, Dynamic, SCHEMAS
from analytics.financial_agent import RemotePlanner

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training-data" / "llm"


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    question: str
    expected: dict
    context: dict = field(default_factory=dict)
    scope: Scope = field(default_factory=Scope)
    oracle: str | None = None
    denied: bool = False


def window(end, days):
    return {"start_date": (end - timedelta(days=days - 1)).isoformat(), "end_date": end.isoformat()}


def call(tool, **arguments):
    return {"tool_name": tool, "arguments": arguments}


def analyze(*calls):
    return {"action": "analyze", "tool_calls": list(calls)}


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 원본 평가 사례와 질문별 날짜·식별자 문맥을 변경 없이 읽는다.
def load_legacy(path, ids_path=None, exact_36=False):
    lines = path.read_bytes()
    rows = []
    for line in lines.splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        messages = {message["role"]: message["content"] for message in item.get("messages", [])}
        context = item.get("context")
        if context is None:
            context = json.JSONDecoder().raw_decode(messages["user"].split("[분석 기준정보]", 1)[1].lstrip())[0]
        expected = item.get("expected") or json.loads(messages["assistant"])
        AnalysisPlan.model_validate(expected)
        rows.append(Case(item["id"], item.get("scenario", "legacy"), item["question"], expected, context))
    identity = {"source_sha256": hashlib.sha256(lines).hexdigest()}
    by_id = {row.id: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("평가 사례 ID가 중복됩니다.")
    if ids_path:
        ids = ids_path.read_bytes()
        selection = [line.strip() for line in ids.decode().splitlines() if line.strip()]
        if len(set(selection)) != len(selection) or any(key not in by_id for key in selection):
            raise ValueError("선택 목록에 중복되거나 확인할 수 없는 평가 ID가 있습니다.")
        rows = [by_id[key] for key in selection]
        identity["selection_sha256"] = hashlib.sha256(ids).hexdigest()
    if not rows or (exact_36 and len(rows) != 36):
        raise ValueError("비교 기준 평가셋에는 정확히 36개 사례가 있어야 합니다." if exact_36 else "평가 사례가 없습니다.")
    return rows, identity


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 실제 관측 기준일에 맞춘 분석 의도별 복수 표현과 기대 계획을 만든다.
def live_cases(as_of, default, first_payment, scope_pair=None):
    current = window(as_of, 7)
    previous = window(as_of - timedelta(days=7), 7)
    last_sunday = as_of - timedelta(days=as_of.weekday() + 1)
    forecast = call("forecast_transactions", horizon=7)
    stats = call("get_statistics", **current)
    trend = call("get_transaction_trend", **current, period="daily")
    anomaly = call("detect_anomalies", **current)
    comparison = call("dynamic_analysis", filters=current, group_by=[], metrics=["payment_amount_sum"],
                      comparison="previous")
    cancel_rank = call("dynamic_analysis", filters=current, group_by=["platform_id"], metrics=["cancel_rate"],
                       sort_by="cancel_rate", descending=True, limit=3)
    growth_rank = call("dynamic_analysis", filters=current, group_by=["industry"], metrics=["payment_amount_sum"],
                       comparison="previous", sort_by="payment_amount_sum_change_ratio", descending=True, limit=3)
    cutoff = call("dynamic_analysis", filters=current, group_by=["platform_id"], metrics=["payment_amount_sum"],
                  having=[{"metric": "payment_amount_sum", "operator": "gte", "value": 1}])
    condition = call("dynamic_analysis", filters=current, group_by=["platform_id"], metrics=["payment_amount_sum"],
                     comparison="previous", having=[{"metric": "payment_amount_sum_difference", "operator": "lt", "value": 0}])
    dependency = call("dynamic_analysis", filters=current, group_by=["platform_id"], metrics=["cancel_rate"],
                      sort_by="cancel_rate", descending=True)
    dependent_anomaly = {**anomaly, "foreach": {"call_index": 0, "group": "platform_id", "limit": 1}}

    cases = []

    def add(category, expected, *questions, oracle=None, scope=None, denied=False):
        for index, question in enumerate(questions, 1):
            cases.append(Case(f"{category}-{index}", category, question, expected,
                              scope=scope or Scope(), oracle=oracle, denied=denied))

    add("statistics", analyze(stats), "최근 7일 기본 결제 통계를 보여줘.", "최근 7일간 승인 금액과 거래 건수를 알려줘.", oracle="kpi")
    add("trend", analyze(trend), "최근 7일 일별 결제 추이를 그려줘.", "최근 7일간 하루씩 거래 변화가 어땠어?")
    add("forecast", analyze(forecast), "향후 7일 결제금액과 건수를 예측해 줘.", "앞으로 7일 동안 결제가 얼마나 발생할까?")
    add("anomaly", analyze(anomaly), "최근 7일간 결제와 취소 이상징후를 찾아줘.")
    add("legacy-compare", analyze(call("compare_periods", **current)), "최근 7일 기본 통계를 바로 직전 7일과 비교해 줘.")
    for suffix, question in (
        ("merchant_clusters", "최근 7일 입점사의 거래 특성을 군집으로 나눠줘."),
        ("payment_clusters", "최근 7일 결제들의 패턴 군집을 확인해 줘."),
        ("association_rules", "최근 7일 함께 나타나는 카드와 결제 특성의 연관규칙을 찾아줘."),
    ):
        name = "find_association_rules" if suffix == "association_rules" else f"analyze_{suffix}"
        add(suffix, analyze(call(name, **current)), question)
    add("independent", analyze(stats, anomaly), "최근 7일 결제 통계랑 이상징후를 함께 보여줘.",
        "최근 7일 범위에서 지급액을 제외한 기본 결제 통계와 결제·취소 이상 경보를 각각 알려줘.")
    prior_week = window(last_sunday, 7)
    add("independent-periods", analyze(call("get_statistics", **prior_week), trend),
        "지난주 기본 통계를 보여주고, 최근 7일 일별 추이는 별도로 보여줘.",
        "지난 주에는 결제 실적이 어땠고, 최근 7일의 일별 거래 추이는 어땠어?")
    add("relative", analyze(call("get_statistics", **window(last_sunday, 7))), "지난주 기본 결제 통계를 보여줘.",
        "지난 주의 원승인 금액과 건수를 알려줘.", oracle="kpi")
    if default:
        add("default-period", analyze(call("get_statistics", **default)), "리포트 기본 기간으로 결제 통계를 알려줘.",
            "기본 결제 통계를 확인할래.", oracle="kpi")
    dates = [f"{item['start_date']}~{item['end_date']}" for item in (previous, current)]
    explicit = call("dynamic_analysis", filters=current, group_by=[], metrics=["payment_amount_sum"], comparison=previous)
    add("two-periods", analyze(explicit), f"{dates[0]} 대비 {dates[1]} 승인금액이 얼마나 바뀌었어?",
        f"{dates[1]}의 결제금액을 {dates[0]}와 비교해 줘.", oracle="dynamic")
    add("previous-window", analyze(comparison), "최근 7일 승인금액이 전기 대비 얼마나 변했는지 맞춤 집계로 보여줘.", oracle="dynamic")
    add("cancel-rank", analyze(cancel_rank), "최근 7일 취소율 상위 3개 플랫폼을 알려줘.",
        "최근 7일 동안 플랫폼별로 취소 비율이 높은 순서의 상위 3곳을 뽑아 줘.", oracle="dynamic")
    add("growth-rank", analyze(growth_rank), "최근 7일 직전 기간 대비 결제금액 증감률 상위 3개 업종을 보여줘.",
        "최근 7일 업종별 승인금액을 전기 대비 변화율이 높은 순으로 상위 3개 정리해 줘.", oracle="dynamic")
    add("conditional", analyze(condition), "최근 7일 직전 기간보다 결제금액이 감소한 플랫폼만 보여줘.",
        "최근 7일 승인금액이 이전 기간보다 줄어든 플랫폼을 골라 줘.", oracle="dynamic")
    add("threshold", analyze(cutoff), "최근 7일 플랫폼별 승인금액이 1원 이상인 곳을 보여줘.",
        "최근 7일 승인금액 1원 이상 조건에 맞는 플랫폼과 결제 합계를 보여줘.", oracle="dynamic")
    add("dependent", analyze(dependency, dependent_anomaly), "최근 7일 취소율이 가장 높은 플랫폼의 이상징후를 분석해 줘.",
        "최근 7일 중 취소율 1위 플랫폼을 먼저 찾고 그곳의 이상징후를 확인해 줘.", oracle="dependent")
    cluster_source = call("dynamic_analysis", filters=current, group_by=["platform_id"],
                          metrics=["transaction_count"], sort_by="transaction_count", descending=True, limit=3)
    cluster_target = {**call("analyze_payment_clusters", **current),
                      "foreach": {"call_index": 0, "group": "platform_id", "limit": 3}}
    add("dependent-clusters", analyze(cluster_source, cluster_target),
        "최근 7일 거래건수 상위 3개 플랫폼의 결제 패턴 군집을 비교해 줘.",
        "최근 7일 동안 거래가 가장 많았던 플랫폼 세 곳을 추린 뒤 각각 결제를 군집 분석해 줘.")
    forecast_source = call("dynamic_analysis", filters=current, group_by=["industry"],
                           metrics=["payment_amount_sum"], comparison="previous",
                           sort_by="payment_amount_sum_difference", descending=False,
                           having=[{"metric": "payment_amount_sum_difference", "operator": "lt", "value": 0}])
    forecast_target = {**forecast, "foreach": {"call_index": 0, "group": "industry", "limit": 1}}
    add("dependent-forecast", analyze(forecast_source, forecast_target),
        "최근 7일 결제금액이 가장 많이 감소한 업종의 향후 7일 매출을 예측해 줘.",
        "최근 7일과 직전 기간을 비교해 승인액이 가장 크게 떨어진 업종을 골라 앞으로 7일 결제액을 예측해 줘.")
    add("clarify", {"action": "clarify", "message": "조회할 입점사와 플랫폼을 지정해 주세요."}, "그 입점사의 성과 좀 보여줘.", "어느 회사인지 아직 정하지 않았는데 그곳의 통계를 봐줘.")
    add("unsupported", {"action": "unsupported", "message": "금융 분석 도구에서 지원하지 않는 요청입니다."}, "고객의 주민등록번호와 주소별로 재구매율을 알려줘.",
        "지난주 결제 기록을 데이터베이스에서 삭제해 줘.")
    empty_end = first_payment - timedelta(days=1)
    empty = window(empty_end, 2)
    add("no-data", analyze(call("get_statistics", **empty)), f"{empty['start_date']}~{empty['end_date']} 결제 통계를 보여줘.", oracle="no-data")
    if scope_pair:
        authorized, other = scope_pair
        scope = Scope(platform_id=authorized)
        add("outside-scope", {"action": "clarify", "message": "인가 범위의 플랫폼 코드를 지정해 주세요."}, f"플랫폼 코드 {other}의 최근 7일 결제 통계를 보여줘.",
            f"가맹점별 통계를 플랫폼 ID {other}로 제한해서 보여줘.", scope=scope, denied=True)
    return cases


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 기업금융·리스크·시장·결제 인사이트 업무의 새로운 표현과 기대 계획을 구성한다.
def workflow_cases(as_of, default):
    recent = window(as_of, 30)
    weekly = window(as_of, 7)
    month_index = as_of.year * 12 + as_of.month - 2
    year, month = divmod(month_index, 12)
    rolling_month = window(as_of, (as_of - date(year, month + 1, min(
        as_of.day, ((as_of.replace(day=1) - timedelta(days=1)).day),
    ))).days)
    month_start = as_of.replace(day=1)
    this_month = window(as_of, as_of.day)
    prior_end = month_start - timedelta(days=1)
    last_month = window(prior_end, prior_end.day)
    cases = []

    def aggregate(period, group, metric, **options):
        return call("dynamic_analysis", filters=period, group_by=[group], metrics=[metric], **options)

    def follow(tool_call, group, count):
        return {**tool_call, "foreach": {"call_index": 0, "group": group, "limit": count}}

    def add(category, calls, *questions, oracle="workflow"):
        for index, question in enumerate(questions, 1):
            cases.append(Case(f"{category}-{index}", category, question, analyze(*calls), oracle=oracle))

    platform, industry = "platform_id", "industry"
    amount, count, rate = "payment_amount_sum", "transaction_count", "cancel_rate"
    grow = amount + "_change_ratio"
    decrease = [{"metric": amount + "_difference", "operator": "lt", "value": 0}]
    add("growth-forecast", (
        aggregate(recent, platform, amount, comparison="previous", sort_by=grow, descending=True, limit=3),
        follow(call("forecast_transactions", horizon=30), platform, 3),
    ), "최근 30일 플랫폼별 승인금액을 전기와 비교해 증가율 높은 세 곳을 골라 향후 30일을 전망해 줘.",
       "최근 30일 결제금액 성장률 상위 3개 플랫폼을 찾아서 앞으로 30일 결제를 예측해 줘.")
    add("growth-industries", (call(
        "dynamic_analysis", filters=default, group_by=[industry], metrics=[amount, count], comparison="previous",
        having=[{"metric": amount + "_difference", "operator": "gt", "value": 0}],
    ),), "결제 실적이 증가한 업종을 골라 성장률과 거래건수를 비교해 줘.")
    add("merchant-profile", (
        aggregate(weekly, platform, amount, sort_by=amount, limit=2),
        follow(call("analyze_merchant_clusters", **weekly), platform, 2),
    ), "최근 7일 승인액 상위 두 곳의 플랫폼을 찾아 입점사 군집을 비교해 줘.")
    add("cancel-risk", (
        aggregate(recent, platform, rate, comparison="previous",
                  having=[{"metric": rate + "_difference", "operator": "gt", "value": 0}]),
        follow(call("detect_anomalies", **recent), platform, 5),
    ), "최근 30일 취소 비율이 증가한 플랫폼을 선별해 결제와 취소의 이상징후를 확인해 줘.")
    add("risk-trend", (
        aggregate(weekly, platform, rate, sort_by=rate, descending=True, limit=1),
        follow(call("get_transaction_trend", **weekly, period="daily"), platform, 1),
        follow(call("detect_anomalies", **weekly), platform, 1),
    ), "최근 7일 취소 비율이 가장 높은 플랫폼의 일별 결제 추이와 이상징후를 보여줘.",
       "최근 7일 플랫폼별 취소율 1위인 곳을 찾아 일별 거래 추이와 이상 경보를 확인해 줘.")
    add("decrease-risk", (
        aggregate(weekly, platform, amount, comparison="previous", having=decrease),
        follow(call("get_statistics", **weekly), platform, 5),
        follow(call("detect_anomalies", **weekly), platform, 5),
    ), "최근 7일 전기 대비 승인액이 줄어든 플랫폼의 거래 특성과 이상징후를 확인해 줘.")
    add("industry-outlook", (
        aggregate(rolling_month, industry, amount, comparison="previous", having=decrease,
                  sort_by=amount + "_difference", descending=False, limit=1),
        follow(call("get_transaction_trend", **rolling_month, period="daily"), industry, 1),
        follow(call("forecast_transactions", horizon=7), industry, 1),
    ), "최근 한 달 결제금액이 가장 크게 감소한 업종을 골라 일별 결제 추이와 향후 7일 전망을 보여줘.")
    add("industry-decline-rank", (
        aggregate(weekly, industry, amount, comparison="previous", having=decrease,
                  sort_by=grow, descending=False, limit=3),
    ), "최근 7일 업종별 승인금액 감소율 상위 세 곳을 보여줘.")
    add("calendar-compare", (
        call("dynamic_analysis", filters=this_month, group_by=[industry], metrics=[amount, count], comparison=last_month),
    ), "지난달과 이번 달의 업종별 결제 실적을 비교해 줘.")
    add("independent-windows", (
        call("get_statistics", **weekly), call("detect_anomalies", **recent),
    ), "최근 7일 결제 실적을 보고 최근 30일 이상 경보도 따로 확인하고 싶어.", oracle=None)
    add("industry-cross", (
        aggregate(weekly, industry, amount, sort_by=amount, limit=3),
        follow(call("dynamic_analysis", filters=weekly, group_by=["card_type", "payment_method"],
                    metrics=[count, amount]), industry, 3),
    ), "최근 7일간 승인금액 상위 세 개 업종의 카드 종류와 결제 수단별 이용 특성을 비교해 줘.")
    add("pattern-rules", (
        aggregate(weekly, platform, count, sort_by=count, limit=2),
        follow(call("analyze_payment_clusters", **weekly), platform, 2),
        follow(call("find_association_rules", **weekly), platform, 2),
    ), "최근 7일 거래 건수가 많은 플랫폼 두 곳을 뽑아 결제 패턴 군집과 연관규칙을 분석해 줘.")
    return cases


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 학습 스키마와 현재 스키마를 비교하고 서버 소스의 제약 적용 후보 행을 출력한다.
def contract_check(server_source):
    legacy = json.loads((TRAINING / "analysis_plan_schema.json").read_text())
    current = AnalysisPlan.model_json_schema()
    legacy_args = legacy["$defs"]["AnalysisToolCall"]["properties"]["arguments"]
    legacy_tools = json.loads((TRAINING / "tool_schemas.json").read_text())
    dynamic = next(tool["function"]["parameters"] for tool in legacy_tools
                   if tool["function"]["name"] == "dynamic_analysis")
    result = {
        "legacy_dynamic_fields": sorted(dynamic["properties"]),
        "legacy_dynamic_metrics": dynamic["properties"]["metrics"]["items"].get("enum"),
        "legacy_tool_call_fields": sorted(legacy["$defs"]["AnalysisToolCall"]["properties"]),
        "current_tool_call_fields": sorted(current["$defs"]["AnalysisToolCall"]["properties"]),
        "legacy_arguments_allow_extra": legacy_args.get("additionalProperties"),
        "new_dynamic_fields": sorted(set(Dynamic.model_fields) - {"filters", "group_by", "metrics", "sort_by", "descending", "limit"}),
        "tool_count": len(SCHEMAS),
        "legacy_dataset_rows": sum(bool(line.strip()) for line in (TRAINING / "test.jsonl").read_bytes().splitlines()),
        "possible_server_enforcement_lines": None,
    }
    if server_source:
        pattern = ("response_format", "json_schema", "grammar", "guided_json", "AnalysisPlan", "feedback", "tool_schemas")
        result["possible_server_enforcement_lines"] = {
            term: [index for index, line in enumerate(server_source.read_text().splitlines(), 1) if term in line]
            for term in pattern
        }
    return result


def parse_plan(raw):
    try:
        return AnalysisPlan.model_validate_json(raw) if isinstance(raw, str) else AnalysisPlan.model_validate(raw)
    except (TypeError, ValueError):
        return None


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 단일 호출의 부가 지표는 허용하면서 지정한 그룹·조건·날짜의 일치 여부를 확인한다.
def contains(actual, expected):
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(key in actual and contains(actual[key], value) for key, value in expected.items())
    if isinstance(expected, list) and isinstance(actual, list):
        return all(any(contains(item, value) for item in actual) for value in expected)
    return actual == expected


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 도구 선택과 인자 점수를 각각 계산하고 동일 도구의 여러 호출을 중복 매칭하지 않는다.
def plan_score(actual, expected, *, exact=False):
    expected_calls = expected.get("tool_calls", [])
    actual_calls = (actual or {}).get("tool_calls", [])
    action = (actual or {}).get("action") == expected["action"]
    tools = Counter(item["tool_name"] for item in actual_calls) == Counter(item["tool_name"] for item in expected_calls)
    remaining = list(actual_calls)
    arguments = action and tools
    for target in expected_calls:
        matched = None
        for index, item in enumerate(remaining):
            if "foreach" in target:
                if item.get("foreach") != target["foreach"]:
                    continue
            options = item.get("arguments", {})
            wanted = target["arguments"]
            if item["tool_name"] == target["tool_name"] and (options == wanted if exact else contains(options, wanted)):
                restricted = ("filters", "group_by", "having")
                if any(key in wanted and options[key] != wanted[key] for key in restricted):
                    continue
                matched = index
                break
        if matched is None:
            arguments = False
        else:
            remaining.pop(matched)
    return {"action_accuracy": action, "tool_accuracy": action and tools if expected_calls else None,
            "argument_accuracy": arguments if expected_calls else None}


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 도구와 독립된 고정 읽기 전용 SQL로 승인·취소 및 원승인 분모를 집계한다.
def oracle_rows(scope, date_range, group=None):
    if group not in (None, "industry", "platform_id"):
        raise ValueError("평가에 등록되지 않은 그룹입니다.")
    period = Period.model_validate(date_range)
    start, end = utc_window(period)
    approved = "payment_date BETWEEN %s AND %s"
    canceled = "canceled_at >= %s AND canceled_at < %s"
    dates = (period.start_date, period.end_date)
    times = (start, end)
    columns = (
        f"SUM(CASE WHEN {approved} THEN payment_amount ELSE 0 END) AS amount, "
        f"SUM(CASE WHEN {approved} THEN 1 ELSE 0 END) AS count, "
        f"SUM(CASE WHEN {approved} AND canceled_at < %s THEN 1 ELSE 0 END) AS cohort, "
        f"SUM(CASE WHEN {canceled} THEN cancel_amount ELSE 0 END) AS cancel_amount, "
        f"SUM(CASE WHEN {canceled} THEN 1 ELSE 0 END) AS cancel_count"
    )
    with report_cursor() as cursor:
        rows = select(cursor, "analytics_payment", f"{group}, {columns}" if group else columns,
                      filters(scope, period), f"{approved} OR ({canceled})",
                      (*dates, *dates, *dates, end, *times, *times, *dates, *times),
                      f"GROUP BY {group}" if group else "")
    return {row[group] if group else None: row for row in rows if row["count"] or row["cancel_count"]}


def equivalent(a, b):
    if a is None or b is None:
        return a is None and b is None
    try:
        if isinstance(b, (Decimal, int)):
            return Decimal(str(a)) == Decimal(b)
        return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-8)
    except (InvalidOperation, TypeError, ValueError):
        return False


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 독립 SQL로 집계 수치와 순위를 검산하고 실제 후속 Tool이 선택한 대상을 대조한다.
def check_answer(case, payload, graph):
    if case.denied:
        return graph.get("tool_runs", 0) == 0 and payload["status"] in ("clarify", "error")
    expected = case.expected
    if expected["action"] != "analyze":
        return payload["status"] == expected["action"] and graph.get("tool_runs", 0) == 0
    if not case.oracle:
        return None
    args = expected["tool_calls"][0]["arguments"]
    dates = args.get("filters", args)
    groups = args.get("group_by", [])
    group = groups[0] if groups else None
    current = oracle_rows(case.scope, dates, group)
    if case.oracle == "no-data" or not current:
        return not current and payload["status"] == "no_data" and not (payload["kpis"] or payload["tables"])
    if case.oracle == "kpi":
        row = current[None]
        kpis = {item["label"]: item["value"] for item in payload["kpis"]}
        return (payload["status"] == "success"
                and all(equivalent(kpis.get(label), row[key]) for label, key in (
                    ("원승인 결제금액", "amount"), ("거래건수", "count"),
                    ("취소액", "cancel_amount"), ("취소건수", "cancel_count"),
                ))
                and equivalent(kpis.get("순매출"), row["amount"] - row["cancel_amount"])
                and f"{int(row['amount']):,}원" in payload["summary"]
                and f"{int(row['count']):,}건" in payload["summary"])

    previous = {}
    compare = args.get("comparison")
    if compare == "previous":
        start, end = (date.fromisoformat(dates[key]) for key in ("start_date", "end_date"))
        compare = window(start - timedelta(days=1), (end - start).days + 1)
    if compare:
        previous = oracle_rows(case.scope, compare, group)
    def value(metric, row):
        if row is None:
            return None
        if metric == "cancel_rate":
            return float(row["cohort"] / row["count"]) if row["count"] else None
        return row[{"payment_amount_sum": "amount", "transaction_count": "count"}[metric]]

    operators = {"gt": gt, "gte": ge, "lt": lt, "lte": le, "eq": eq}
    wanted = {}
    for key, row in current.items():
        record = {}
        for metric in args["metrics"]:
            amount = value(metric, row)
            record[metric] = amount
            if compare:
                baseline = value(metric, previous.get(key))
                delta = amount - baseline if amount is not None and baseline is not None else None
                record.update({metric + "_previous": baseline, metric + "_difference": delta,
                               metric + "_change_ratio": float(delta / baseline)
                               if delta is not None and baseline > 0 else None})
        if all(record[cond["metric"]] is not None and
               operators[cond["operator"]](record[cond["metric"]], cond["value"]) for cond in args.get("having", [])):
            wanted[key] = record
    if not wanted:
        return payload["status"] == "no_data" and not payload["tables"]
    tables = payload["tables"]
    if not tables:
        return False
    rows = tables[0]["rows"]
    key_order = [row.get(group) if group else None for row in rows]
    acceptable_size = min(len(wanted), args.get("limit", 50))
    enough_rows = 1 <= len(rows) <= acceptable_size if case.oracle == "dependent" else len(rows) == acceptable_size
    if not enough_rows or len(set(key_order)) != len(rows):
        return False
    if any(key not in wanted or any(not equivalent(row.get(name), value) for name, value in wanted[key].items())
           for key, row in zip(key_order, rows, strict=True)):
        return False
    sort_by = args.get("sort_by")
    if sort_by:
        scores = [record[sort_by] for record in wanted.values()]
        ordered = sorted((score for score in scores if score is not None), reverse=args.get("descending", True))
        ordered.extend([None] * (len(scores) - len(ordered)))
        if any(not equivalent(wanted[key][sort_by], score) for key, score in zip(key_order, ordered)):
            return False
    if case.oracle in ("dependent", "workflow"):
        statuses = payload["metadata"]["tool_statuses"]
        for target in expected["tool_calls"][1:]:
            reference = target.get("foreach")
            if not reference:
                continue
            chosen = [key for key in key_order if key and (not sort_by or wanted[key][sort_by] is not None)]
            chosen = chosen[:reference["limit"]]
            # Inspect executed results separately from the source aggregate, including when both use dynamic_analysis.
            targets = [item["target"].get(group) for item in graph.get("results", [])
                       if item["tool"] == target["tool_name"] and item.get("source_index") == 0 and item.get("target")]
            if targets != chosen:
                return False
        return bool(statuses)
    return payload["status"] == "success"


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 종합 평가용 FastAPI 요청을 보내고 외부 Planner 호출과 내부 실행 계측을 채집한다.
def run_live(client, case, key):
    from pymysql.connections import Connection
    from pymysql.cursors import Cursor

    trace = {}
    raw = []
    db_times = {"db_io": 0.0, "tool_db_io": 0.0}

    def measure_db(method):
        def timed(*args, **kwargs):
            started = perf_counter()
            during_tool = analysis_deadline.get() is not None
            try:
                return method(*args, **kwargs)
            finally:
                elapsed = (perf_counter() - started) * 1000
                db_times["db_io"] += elapsed
                if during_tool:
                    db_times["tool_db_io"] += elapsed
        return timed
    make_planner = financial_chat.RemotePlanner
    build_agent = financial_chat.build_agent

    def capture_planner(*args, **kwargs):
        planner = make_planner(*args, **kwargs)

        def invoke(*planner_args):
            result = planner(*planner_args)
            raw.append(result)
            return result

        return invoke

    def capture_graph(*args, **kwargs):
        graph = build_agent(*args, **kwargs)

        def invoke(state):
            trace.update(graph.invoke(state))
            return trace

        return SimpleNamespace(invoke=invoke)

    headers = {"X-Analytics-Key": key, "X-Analytics-Role": "BANK_OPERATOR"}
    if case.scope.platform_id:
        headers.update({"X-Analytics-Role": "PLATFORM", "X-Analytics-Platform": case.scope.platform_id})
    with (
        patch.object(financial_chat, "RemotePlanner", capture_planner),
        patch.object(financial_chat, "build_agent", capture_graph),
        patch.object(Connection, "connect", measure_db(Connection.connect)),
        patch.object(Cursor, "execute", measure_db(Cursor.execute)),
    ):
        started = perf_counter()
        reply = client.post("/api/analytics/chat", json={"question": case.question}, headers=headers)
        wall = (perf_counter() - started) * 1000
    try:
        payload = reply.json()
    except ValueError:
        payload = {}
    latest = parse_plan(raw[-1]) if raw else None
    first = parse_plan(raw[0]) if raw else None
    actual = trace.get("plan")
    state_status = payload.get("status")
    statuses = payload.get("metadata", {}).get("tool_statuses", [])
    counts = Counter(entry["status"] for entry in statuses)
    e2e_success = state_status == "success" if case.expected["action"] == "analyze" else None
    if e2e_success is not None and case.oracle == "no-data":
        e2e_success = state_status == "no_data" and trace.get("tool_runs", 0) >= 1
    oracle_error = None
    try:
        verified = check_answer(case, payload, trace) if "status" in payload else False
    except (KeyError, TypeError, ValueError, OSError) as error:
        verified, oracle_error = None, type(error).__name__
    except Exception as error:
        from fastapi import HTTPException
        if not isinstance(error, HTTPException):
            raise
        verified, oracle_error = None, f"HTTP {error.status_code}"
    if case.oracle == "dynamic" and state_status == "no_data":
        e2e_success = bool(verified) and trace.get("tool_runs", 0) > 0
    raw_score = plan_score(latest.model_dump(exclude_none=True) if latest else None, case.expected)
    checked_score = plan_score(actual, case.expected)
    timings = payload.get("metadata", {}).get("timings_ms", {})
    return {
        "id": case.id, "category": case.category, "http_status": reply.status_code, "answer_status": state_status,
        "planner_first_plan_valid": bool(first) if trace.get("planner_calls") else None,
        "planner_plan_valid": bool(latest) if trace.get("planner_calls") else None,
        "plan_validation_success": bool(actual), **checked_score,
        "raw_tool_accuracy": raw_score["tool_accuracy"], "raw_argument_accuracy": raw_score["argument_accuracy"],
        "analysis_execution_success": e2e_success,
        "answer_accuracy": None if case.oracle == "dependent" and verified is True else verified,
        "db_oracle_match": verified if case.oracle else None, "oracle_error": oracle_error, "planner_calls": trace.get("planner_calls", 0),
        "tool_runs": trace.get("tool_runs", 0), "tool_status_counts": dict(counts),
        "timings_ms": {**timings, **db_times, "validation": trace.get("validation_ms"), "client_wall": wall},
    }


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 원본 사례의 기준정보 그대로 Planner를 호출하고 계획 단계만 엄격 비교한다.
def run_legacy(planner, case):
    started = perf_counter()
    try:
        raw = planner(case.question, case.context["data_as_of"], case.context["industry_map"])
        actual = parse_plan(raw)
    except (OSError, ValueError, KeyError):
        actual = None
    elapsed = (perf_counter() - started) * 1000
    return {"id": case.id, "category": case.category, "planner_plan_valid": bool(actual),
            **plan_score(actual.model_dump(exclude_none=True) if actual else None, case.expected, exact=True),
            "planner_calls": 1, "tool_runs": 0, "timings_ms": {"planner": elapsed}}


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 평가 가능한 사례만 지표 분모에 넣고 실행 시간의 평균과 p95를 계산한다.
def summarize(rows):
    scored = {}
    for row in rows:
        for key, value in row.items():
            if isinstance(value, bool):
                total = scored.setdefault(key, {"passed": 0, "evaluated": 0})
                total["passed"] += int(value)
                total["evaluated"] += 1
    for result in scored.values():
        result["rate"] = result["passed"] / result["evaluated"]

    timings = {}
    for name in sorted({field for row in rows for field in row.get("timings_ms", {})}):
        values = sorted(row["timings_ms"][name] for row in rows if row.get("timings_ms", {}).get(name) is not None)
        if values:
            timings[name] = {"n": len(values), "mean": round(mean(values), 2),
                             "p95": round(values[math.ceil(0.95 * len(values)) - 1], 2)}
    return {
        "cases": len(rows), "scores": scored, "timings_ms": timings,
        "planner_calls": sum(row["planner_calls"] for row in rows),
        "tool_runs": sum(row["tool_runs"] for row in rows),
        "retried_cases": sum(row["planner_calls"] > 1 for row in rows),
        "answer_review_needed": sum("answer_accuracy" in row and row["answer_accuracy"] is None for row in rows),
    }


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 검증에 필요한 관측 기간과 실제로 서로 다른 플랫폼 코드 쌍을 읽는다.
def prepare_live_cases():
    as_of, entities, _, default = financial_chat.observation(Scope())
    with report_cursor() as cursor:
        first = select(cursor, "analytics_payment", "MIN(payment_date) AS first_payment", {})[0]["first_payment"]
    if not as_of or not first:
        raise ValueError("라이브 평가 질문을 구성할 정보계 결제 데이터가 없습니다.")
    codes = sorted({row["platform_id"] for row in entities if row["platform_id"]})
    scope_pair = tuple(codes[:2]) if len(codes) > 1 else None
    default_period = default.model_dump(mode="json", include={"start_date", "end_date"}) if default else None
    return live_cases(as_of, default_period, first, scope_pair), {
        "data_as_of": as_of.isoformat(), "default_period_probed": bool(default),
        "outside_scope_probed": bool(scope_pair),
    }


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 동일한 평가 데이터와 선택 목록의 기존 결과에 한해 정확도 차이를 계산한다.
def compare_legacy(existing, identity, rows, summary):
    baseline = existing["suites"]["legacy"]
    if baseline["identity"] != identity or [row["id"] for row in baseline["results"]] != [row["id"] for row in rows]:
        raise ValueError("기존 결과와 평가 데이터, 선택 목록 또는 사례 순서가 다릅니다.")
    old = baseline["summary"]["scores"]
    return {
        key: round(score["rate"] - old[key]["rate"], 6)
        for key, score in summary["scores"].items()
        if key in old and old[key]["evaluated"] == score["evaluated"]
    }


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 서버를 기동하지 않고 계약·회귀·업무별 평가를 선택 실행해 보고한다.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["contract", "legacy", "live", "workflows", "all"], default="contract")
    parser.add_argument("--server-source", type=Path, help="확보한 Planner 서버 소스의 읽기 전용 점검 경로")
    parser.add_argument("--legacy-jsonl", type=Path, default=TRAINING / "test.jsonl")
    parser.add_argument("--legacy-ids", type=Path, help="기존 평가에 사용한 원본 사례 ID 목록")
    parser.add_argument("--require-36", action="store_true", help="기존 사례 수가 36개일 때만 비교")
    parser.add_argument("--compare-baseline", type=Path, help="동일 데이터에서 이전에 저장한 이 스크립트의 결과")
    parser.add_argument("--output", type=Path, help="평가 JSON을 새 파일에 저장")
    options = parser.parse_args()
    if (options.legacy_ids or options.require_36 or options.compare_baseline) and options.suite not in ("legacy", "all"):
        parser.error("기존 평가 선택 및 비교 옵션은 legacy 또는 all에서 사용합니다.")
    from dotenv import load_dotenv

    report = {"contract": contract_check(options.server_source), "suites": {}}
    if options.suite != "contract":
        load_dotenv(ROOT / ".env")
        url = os.getenv("ANALYTICS_PLANNER_URL", "http://127.0.0.1:18001")
        if urlparse(url).hostname not in ("127.0.0.1", "localhost", "::1"):
            parser.error("Planner 연결에는 로컬 터널 주소를 사용하세요.")
        planner_key = os.getenv("ANALYTICS_PLANNER_KEY")
        if not planner_key:
            parser.error("ANALYTICS_PLANNER_KEY 환경변수가 필요합니다.")
        request = Request(url.rstrip("/") + "/health", headers={"Authorization": "Bearer " + planner_key})
        try:
            with urlopen(request, timeout=5):
                pass
        except OSError:
            parser.error("Planner의 /health 연결 또는 인증에 실패했습니다. 터널과 서버 상태를 확인하세요.")
        report["model_id"] = os.getenv("ANALYTICS_EVAL_MODEL_ID")
    if options.suite in ("legacy", "all"):
        cases, identity = load_legacy(options.legacy_jsonl, options.legacy_ids, options.require_36)
        planner = RemotePlanner(url, planner_key, timeout=85)
        rows = [run_legacy(planner, case) for case in cases]
        summary = summarize(rows)
        section = {"identity": identity, "summary": summary, "results": rows}
        if options.compare_baseline:
            section["delta_rate"] = compare_legacy(json.loads(options.compare_baseline.read_text()), identity, rows, summary)
        report["suites"]["legacy"] = section
    if options.suite in ("live", "workflows", "all"):
        from fastapi.testclient import TestClient
        from analytics.api.main import app

        key = os.getenv("ANALYTICS_INTERNAL_KEY")
        if not key:
            parser.error("ANALYTICS_INTERNAL_KEY 환경변수가 필요합니다.")
        cases, details = prepare_live_cases()
        if options.suite == "workflows":
            as_of, _, _, default = financial_chat.observation(Scope())
            fallback = window(as_of, 30)
            default = default.model_dump(mode="json", include={"start_date", "end_date"}) if default else fallback
            cases = workflow_cases(as_of, default)
        with TestClient(app, raise_server_exceptions=False) as client:
            rows = [run_live(client, case, key) for case in cases]
        by_category = {
            category: summarize([row for row in rows if row["category"] == category])
            for category in dict.fromkeys(row["category"] for row in rows)
        }
        section_name = "workflows" if options.suite == "workflows" else "live"
        report["suites"][section_name] = {"fixture": details, "summary": summarize(rows),
                                         "by_category": by_category, "results": rows}
    encoded = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if options.output:
        with options.output.open("x", encoding="utf-8") as output:
            output.write(encoded + "\n")
    else:
        print(encoded)


if __name__ == "__main__":
    main()
