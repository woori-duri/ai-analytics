# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 원격 Planner의 계획을 검증하고 정보계 도구와 응답 구성의 실행 시간을 계측한다.
import json
import logging
import re
from calendar import monthrange
from copy import deepcopy
from datetime import date, timedelta
from time import perf_counter
from typing import TypedDict
from urllib.request import Request, urlopen

from langgraph.graph import END, START, StateGraph

# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 명확한 상대 기간을 데이터 기준일의 달력으로 계산한다.
def normalize_recent_dates(raw, question, data_as_of):
    plan = json.loads(raw) if isinstance(raw, str) else deepcopy(raw)
    if plan.get("action") != "analyze":
        return plan
    periods = list(re.finditer(
        r"(?:최근|지난)\s*(\d{1,3})\s*(개월|주|일)(?![\d\s]*(?:전|부터|까지))"
        r"|(지난|이번)\s*(주|달|월)", question,
    ))
    if len(periods) != 1 or re.search(r"\d{4}[-./]\d|\d+\s*월\s*\d+\s*일|\d+\s*일\s*전", question):
        return plan
    as_of = date.fromisoformat(data_as_of)
    end = as_of
    count, unit, calendar_period, calendar_unit = periods[0].groups()
    if count:
        count = int(count)
        if not 1 <= count <= {"일": 366, "주": 52, "개월": 12}[unit]:
            return plan
        if unit == "개월":
            index = as_of.year * 12 + as_of.month - 1 - count
            year, month = divmod(index, 12)
            day = min(as_of.day, monthrange(year, month + 1)[1])
            start = date(year, month + 1, day) + timedelta(days=1)
        else:
            start = end - timedelta(days=count * (7 if unit == "주" else 1) - 1)
    else:
        start = as_of - timedelta(days=as_of.weekday()) if calendar_unit == "주" else as_of.replace(day=1)
        if calendar_period == "지난":
            end = start - timedelta(days=1)
            start = end - timedelta(days=6) if calendar_unit == "주" else end.replace(day=1)
    for call in plan.get("tool_calls", []):
        if call.get("tool_name") == "forecast_transactions":
            continue
        args = call.get("arguments", {})
        selected = args.get("filters", args)
        if "start_date" in selected and "end_date" in selected:
            selected.update(start_date=start.isoformat(), end_date=end.isoformat())
    return plan


# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 인가 범위의 플랫폼과 입점사 식별자를 검사한다.
def build_entity_guard(frame, industry_map):
    # 식별자 유효성 검증이며 권한 검증을 대체하지 않는다.
    platforms = set(frame['platform_id'].dropna().astype(str))
    merchants = set(frame['merchant_id'].dropna().astype(str))
    industries = set(frame['industry'].dropna().astype(str))
    industry_aliases = {alias: code for code, alias in industry_map.items() if alias != code}
    pairs = set(map(tuple, frame[['platform_id', 'merchant_id']].dropna().astype(str).drop_duplicates().itertuples(index=False, name=None)))

    def mentions(question, values):
        found = set()
        for value in values:
            code = re.escape(value)
            if not value:
                continue
            if value.isdigit() and not re.search(r"(?:코드|ID|id)\s*[:=]?\s*" + code + r"(?![0-9])", question):
                continue
            if re.search(r"(?<![A-Za-z0-9_-])" + code + r"(?![A-Za-z0-9_-])", question):
                found.add(value)
        return found

    def preflight(question):
        merchant_codes = mentions(question, merchants) | set(
            re.findall(r"(?<![A-Za-z0-9_-])EX-M\d+(?![A-Za-z0-9_-])", question)
        )
        platform_codes = mentions(question, platforms) | set(
            re.findall(r"(?<![A-Za-z0-9_-])EX-P\d+(?![A-Za-z0-9_-])", question)
        )
        if merchant_codes - merchants or platform_codes - platforms:
            return "조회 범위에서 확인 가능한 플랫폼·입점사 코드를 입력해 주세요."
        if merchant_codes and not platform_codes:
            return "입점사가 소속된 플랫폼 코드를 알려주세요."
        return None

    def requested_entities(question):
        return {
            "platform_id": mentions(question, platforms),
            "merchant_id": mentions(question, merchants),
            "industry": mentions(question, industries) | {
                code for alias, code in industry_aliases.items() if len(alias) > 1 and alias in question
            },
        }

    def check(question, calls):
        requested_by_field = requested_entities(question)
        by_field = {field: set() for field in requested_by_field}
        for call in calls:
            args = call["arguments"]
            selected = args.get("filters", args)
            platform, merchant, industry = (selected.get(key) for key in by_field)
            if platform is not None and platform not in platforms:
                raise ValueError("등록되지 않은 플랫폼 코드")
            if merchant is not None and (platform, merchant) not in pairs:
                raise ValueError("등록되지 않은 플랫폼·입점사 조합")
            if industry is not None and industry not in industries:
                raise ValueError("등록되지 않은 업종 코드")
            for field in by_field:
                by_field[field].add(selected.get(field))
        for field, requested in requested_by_field.items():
            if requested and requested != by_field[field]:
                raise ValueError("질문에 지정된 대상 필터 누락 또는 불일치")

    return preflight, check


class RemotePlanner:
    def __init__(self, url, key, timeout=90):
        self.url, self.key, self.timeout = url.rstrip("/"), key, timeout

    # 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 기존 Bearer 인증과 요청 계약으로 Planner가 반환한 분석 계획을 읽는다.
    def __call__(self, question, data_as_of, industry_map, feedback=""):
        body = json.dumps({
            "question": question, "data_as_of": data_as_of,
            "industry_map": industry_map, "feedback": feedback,
        }, ensure_ascii=False).encode()
        request = Request(
            self.url + "/plan", data=body, method="POST",
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.key},
        )
        with urlopen(request, timeout=self.timeout) as result:
            return json.loads(result.read(65537))["raw"]


class State(TypedDict, total=False):
    question: str
    data_as_of: str
    industry_map: dict
    attempts: int
    feedback: str
    raw: str | dict
    plan: dict
    results: list
    error: str
    response: dict
    verified_message: str
    planner_ms: float
    tools_ms: float
    answer_ms: float


# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: LangGraph 단계별 실행 시간을 계측하고 Planner 재시도 시간을 합산한다.
def build_agent(planner, registry, parse_plan, validate_call, safe_json, present, check_scope, entity_guard):
    def plan_node(state):
        attempts = state.get("attempts", 0) + 1
        elapsed = state.get("planner_ms", 0.0)
        started = None
        try:
            message = entity_guard[0](state["question"])
            if message:
                return {
                    "raw": {"action": "clarify", "message": message},
                    "attempts": attempts, "verified_message": message,
                }
            started = perf_counter()
            raw = planner(state["question"], state["data_as_of"], state["industry_map"], state.get("feedback", ""))
            return {"raw": raw, "attempts": attempts, "planner_ms": elapsed + (perf_counter() - started) * 1000}
        except Exception:
            if started is not None:
                elapsed += (perf_counter() - started) * 1000
            return {"error": "LLM 추론 서버에 연결할 수 없거나 응답이 지연되었습니다.",
                    "attempts": attempts, "planner_ms": elapsed}

    def validate_node(state):
        try:
            plan = parse_plan(normalize_recent_dates(state["raw"], state["question"], state["data_as_of"]))
            calls = []
            as_of = date.fromisoformat(state["data_as_of"])
            for call in plan.tool_calls:
                args = validate_call(call)
                selected = args.get("filters", args)
                for field in ("start_date", "end_date", "origin_date"):
                    if selected.get(field) and date.fromisoformat(selected[field]) > as_of:
                        raise ValueError("분석 날짜는 데이터 기준일 이후일 수 없습니다.")
                check_scope(call.tool_name, args)
                calls.append({"tool_name": call.tool_name, "arguments": args})
            if calls:
                entity_guard[1](state["question"], calls)
            data = plan.model_dump(mode="json")
            data["tool_calls"] = calls
            return {"plan": data, "feedback": ""}
        except (TypeError, KeyError, ValueError):
            return {"plan": {}, "feedback": "등록된 Tool, 파라미터, 날짜 범위와 코드, 출력 JSON 규칙을 확인하세요."}
        except Exception:
            return {"plan": {}, "feedback": "승인된 범위의 코드와 날짜를 확인하세요."}

    def execute_node(state):
        started = perf_counter()
        results = []
        for call in state["plan"]["tool_calls"]:
            name, args = call["tool_name"], call["arguments"]
            try:
                result = safe_json(registry[name].invoke(args))
                status = result["status"]
            except Exception:
                logging.getLogger(__name__).warning("Financial tool execution failed: %s", name)
                status, result = "UNAVAILABLE", {}
            results.append({"tool": name, "arguments": args, "status": status, "result": result})
        return {"results": results, "tools_ms": (perf_counter() - started) * 1000}

    def response_node(state):
        started = perf_counter()
        response = present(state)
        return {"response": response, "answer_ms": (perf_counter() - started) * 1000}

    def after_validation(state):
        if not state["plan"]:
            return "make_plan" if state["attempts"] < 2 else "respond"
        return "execute_tools" if state["plan"]["action"] == "analyze" else "respond"

    graph = StateGraph(State)
    graph.add_node("make_plan", plan_node)
    graph.add_node("validate_plan", validate_node)
    graph.add_node("execute_tools", execute_node)
    graph.add_node("respond", response_node)
    graph.add_edge(START, "make_plan")
    graph.add_conditional_edges(
        "make_plan", lambda state: "respond" if state.get("error") else "validate_plan", ["respond", "validate_plan"],
    )
    graph.add_conditional_edges("validate_plan", after_validation, ["make_plan", "respond", "execute_tools"])
    graph.add_edge("execute_tools", "respond")
    graph.add_edge("respond", END)
    return graph.compile()
