# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 실제 분석 API와 저장 산출물에 맞춘 읽기 전용 도구 요청을 검증한다.
"""기존 분석 API와 정보계 필드에 맞춘 PoC 도구 계약."""

from __future__ import annotations

from datetime import date
import json


TOOLS = {
    "summary": "/api/v1/analytics/summary",
    "payments": "/api/v1/analytics/payments",
    "settlements": "/api/v1/analytics/settlements",
    "deposits": "/api/v1/analytics/deposits",
    "payment_methods": "/api/v1/analytics/payment-methods",
    "industries": "/api/v1/analytics/industries",
    "platforms": "/api/v1/analytics/platforms",
    "merchants": "/api/v1/analytics/merchants",
    "forecast": "/api/v1/analytics/predictions",
    "breakdown": "/api/v1/analytics/breakdown",
    "anomalies": "/api/v1/analytics/anomalies",
    "anomaly_detail": "/api/v1/analytics/anomalies/{anomaly_id}",
    "merchant_clusters": "/api/v1/analytics/clusters/merchants",
    "payment_clusters": "/api/v1/analytics/clusters/payments",
    "public_fusion_report": None,
    "dynamic_statistics": None,
}
METRICS = {"gross_sales", "transaction_count", "average_payment_amount", "cancel_amount"}
DIMENSIONS = {
    "industry", "platform_id", "merchant_id", "payment_method", "card_issuer",
    "card_type", "card_owner_type", "installment_months", "easy_pay_provider",
    "weekday", "hour",
}
FILTERS = {"industry", "platform_id", "merchant_id", "payment_method", "card_issuer",
           "card_type", "card_owner_type", "installment_months",
           "easy_pay_provider", "weekday", "hour"}
ALIASES = {"총결제액": "gross_sales", "결제액": "gross_sales",
           "거래 건수": "transaction_count", "평균 결제액": "average_payment_amount",
           "취소금액": "cancel_amount", "우리카드": "WOORI"}
SYSTEM_PROMPT = (
    "당신은 우리두리정산 읽기 전용 분석 요청 분류기입니다. "
    "숫자를 계산하거나 예측값을 만들지 마세요. "
    "도구 호출은 JSON 객체 하나만 출력하세요. "
    "형식은 {\"intent\":\"tool_call\",\"tool\":허용된도구,\"arguments\":객체}입니다. "
    "허용된 도구: " + ", ".join(TOOLS) + ". "
    "단순 기간 추이는 payments 또는 settlements, 단일 기본 분류는 해당 기본 통계 도구를 우선하세요. "
    "breakdown은 1~2개 차원과 업종·플랫폼·입점사 필터만 실행 가능하며, "
    "동적 통계와 공공 융합 리포트는 Mock 계획만 만듭니다. "
    "기본 조회는 start_date,end_date 필수, 기간 단위는 DAY/WEEK/MONTH/QUARTER입니다. "
    "예측은 start_date,end_date,metric,horizon_days 필수이며 7일 또는 30일, GROSS_SALES 또는 TRANSACTION_COUNT만 허용합니다. "
    "동적 계획은 metrics(실제 지표명 목록),group_by(1~2개),filters,period(start_date,end_date),aggregation(SUM/COUNT/AVG/MIXED),comparison(null/PREVIOUS_PERIOD/WEEKDAY_VS_WEEKEND/PREVIOUS_PERIOD_OPPOSING)을 사용합니다. "
    "금융 지표 코드는 gross_sales,transaction_count,average_payment_amount,cancel_amount입니다. "
    "요일은 weekday(월=0, 일=6), 시간은 hour(0~23)입니다. "
    "정보가 부족하면 intent=clarify, 미지원이면 intent=unsupported, "
    "금융 설명이나 가상 결과 해석은 intent=explain과 answer를 사용하세요. "
    "실제 조회 결과가 없는 수치는 말하지 마세요."
)


class ContractError(ValueError):
    """안전하지 않거나 지원되지 않는 구조화 요청."""


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: JSON 응답을 단일 객체로 읽고 허용된 의도와 필드만 남긴다.
def parse_response(raw: str | dict, *, legacy: bool = False) -> dict:
    if isinstance(raw, str):
        try:
            obj = json.loads(raw.strip())
        except json.JSONDecodeError as exc:
            raise ContractError("JSON 객체가 아닙니다.") from exc
    else:
        obj = raw
    if not isinstance(obj, dict) or type(obj.get("intent")) is not str:
        raise ContractError("intent가 있는 JSON 객체가 필요합니다.")
    intent = obj["intent"]
    if intent == "tool_call":
        if set(obj) != {"intent", "tool", "arguments"}:
            raise ContractError("도구 호출 필드가 올바르지 않습니다.")
        return {"intent": intent, "tool": obj["tool"],
                "arguments": validate_tool(obj["tool"], obj["arguments"], legacy=legacy)}
    if intent in {"clarify", "unsupported"}:
        allowed = {"intent", "message", "missing"}
        if set(obj) - allowed or (intent == "clarify" and not obj.get("missing")):
            raise ContractError("예외 응답 필드가 올바르지 않습니다.")
        if "message" in obj and type(obj["message"]) is not str:
            raise ContractError("message는 문자열이어야 합니다.")
        if "missing" in obj and (not isinstance(obj["missing"], list)
                                  or not all(type(x) is str for x in obj["missing"])):
            raise ContractError("missing은 필드명 목록이어야 합니다.")
        return obj
    if intent == "explain":
        if set(obj) != {"intent", "answer"} or type(obj["answer"]) is not str:
            raise ContractError("설명 응답 필드가 올바르지 않습니다.")
        return obj
    raise ContractError("지원하지 않는 의도입니다.")


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 기간의 날짜 형식과 시작·종료 순서를 검증한다.
def check_dates(start: object, end: object) -> None:
    try:
        a, b = date.fromisoformat(start), date.fromisoformat(end)
    except (TypeError, ValueError) as exc:
        raise ContractError("start_date와 end_date는 YYYY-MM-DD 형식이어야 합니다.") from exc
    if a > b:
        raise ContractError("시작일이 종료일보다 늦습니다.")


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 허용된 읽기 전용 도구의 인자와 분석 계획을 엄격하게 확인한다.
def validate_tool(tool: object, args: object, *, legacy: bool = False) -> dict:
    if type(tool) is not str or tool not in TOOLS or not isinstance(args, dict):
        raise ContractError("허용되지 않은 도구 또는 인자입니다.")
    args = dict(args)
    if tool in {"merchant_clusters", "payment_clusters"}:
        if args:
            raise ContractError("군집 조회에는 인자가 없습니다.")
        return args
    if tool == "anomaly_detail":
        if set(args) != {"anomaly_id"} or type(args["anomaly_id"]) is not str or not args["anomaly_id"].strip():
            raise ContractError("탐지 ID가 필요합니다.")
        return args
    if tool == "public_fusion_report":
        if set(args) != {"metric", "horizon_days"} or type(args["metric"]) is not str or args["metric"] not in {"GROSS_SALES", "TRANSACTION_COUNT"} or type(args["horizon_days"]) is not int or args["horizon_days"] not in {7, 30}:
            raise ContractError("공공 융합 리포트 지표 또는 기간이 올바르지 않습니다.")
        return args
    if tool == "forecast":
        allowed = {"start_date", "end_date", "metric", "horizon_days", "industry", "platform_id"}
        if set(args) - allowed or type(args.get("metric")) is not str or args["metric"] not in {"GROSS_SALES", "TRANSACTION_COUNT"}:
            raise ContractError("예측 지표 또는 필드가 올바르지 않습니다.")
        if not legacy or "start_date" in args or "end_date" in args:
            check_dates(args.get("start_date"), args.get("end_date"))
        if type(args.get("horizon_days")) is not int or args["horizon_days"] not in (7, 30):
            raise ContractError("예측 기간은 7일 또는 30일입니다.")
        if args.get("industry") and args.get("platform_id"):
            raise ContractError("복합 예측 단위는 지원되지 않습니다.")
        for key in ("industry", "platform_id"):
            if key in args and (type(args[key]) is not str or not args[key].strip()):
                raise ContractError("예측 필터가 올바르지 않습니다.")
        return args
    if tool == "dynamic_statistics":
        if set(args) != {"metrics", "group_by", "filters", "period", "aggregation", "comparison"}:
            raise ContractError("동적 분석 계획 필드가 부족하거나 초과했습니다.")
        metrics = [ALIASES.get(x, x) for x in args["metrics"]] if isinstance(args["metrics"], list) and all(type(x) is str for x in args["metrics"]) else []
        if not metrics or any(type(x) is not str for x in metrics) or len(set(metrics)) != len(metrics) or any(x not in METRICS for x in metrics):
            raise ContractError("지원하지 않는 분석 지표입니다.")
        group = args["group_by"]
        if not isinstance(group, list) or not 1 <= len(group) <= 2 or any(type(x) is not str for x in group) or len(set(group)) != len(group) or any(x not in DIMENSIONS for x in group):
            raise ContractError("그룹화 차원은 서로 다른 1~2개여야 합니다.")
        filters = args["filters"]
        if not isinstance(filters, dict) or set(filters) - FILTERS:
            raise ContractError("지원하지 않는 필터입니다.")
        for key, value in filters.items():
            if key == "weekday":
                if not isinstance(value, list) or not value or any(type(x) is not int or x not in range(7) for x in value):
                    raise ContractError("weekday는 0~6 목록이어야 합니다.")
            elif key == "hour":
                if type(value) is not int or value not in range(24):
                    raise ContractError("hour는 0~23이어야 합니다.")
            elif key == "installment_months":
                if type(value) is not int or value < 0:
                    raise ContractError("할부 개월 수가 올바르지 않습니다.")
            elif type(value) is not str or not value.strip():
                raise ContractError("필터 값은 비어 있지 않은 문자열이어야 합니다.")
        period = args["period"]
        if not isinstance(period, dict) or set(period) != {"start_date", "end_date"}:
            raise ContractError("분석 기간이 필요합니다.")
        check_dates(period["start_date"], period["end_date"])
        if type(args["aggregation"]) is not str or args["aggregation"] not in {"SUM", "COUNT", "AVG", "MIXED"} or type(args["comparison"]) not in {str, type(None)} or args["comparison"] not in {None, "PREVIOUS_PERIOD", "WEEKDAY_VS_WEEKEND", "PREVIOUS_PERIOD_OPPOSING"}:
            raise ContractError("집계 또는 비교 방식이 올바르지 않습니다.")
        expected_aggregation = ({"gross_sales": "SUM", "cancel_amount": "SUM",
                                 "transaction_count": "COUNT",
                                 "average_payment_amount": "AVG"}[metrics[0]]
                                if len(metrics) == 1 else "MIXED")
        if args["aggregation"] != expected_aggregation:
            raise ContractError("지표와 집계 방식이 일치하지 않습니다.")
        args["metrics"] = metrics
        return args
    if tool == "breakdown":
        allowed = {"start_date", "end_date", "group_by", "platform_id", "merchant_id", "industry"}
        if set(args) - allowed:
            raise ContractError("교차 분석 인자가 올바르지 않습니다.")
        check_dates(args.get("start_date"), args.get("end_date"))
        group = args.get("group_by")
        if not isinstance(group, list) or not 1 <= len(group) <= 2 or any(type(x) is not str for x in group) or len(set(group)) != len(group) or any(x not in DIMENSIONS for x in group):
            raise ContractError("교차 분석 차원은 서로 다른 1~2개여야 합니다.")
        for key in ("platform_id", "merchant_id", "industry"):
            if key in args and (type(args[key]) is not str or not args[key].strip()):
                raise ContractError("빈 필터 값은 허용되지 않습니다.")
        return args
    common = {"start_date", "end_date", "platform_id"}
    allowed_by_tool = {
        "summary": common | {"merchant_id"},
        "payments": common | {"merchant_id", "industry", "group_by"},
        "settlements": common | {"merchant_id", "group_by", "recipient_type"},
        "payment_methods": common | {"merchant_id", "industry"},
        "industries": common | {"merchant_id", "industry"},
        "platforms": common | {"industry"},
        "merchants": common | {"industry"},
        "deposits": common | {"pg_id"},
        "anomalies": common | {"merchant_id", "industry"},
    }
    allowed = allowed_by_tool[tool]
    if set(args) - allowed:
        raise ContractError("기본 통계 인자에 지원하지 않는 필드가 있습니다.")
    check_dates(args.get("start_date"), args.get("end_date"))
    if tool in {"payments", "settlements"}:
        if args.get("group_by", "DAY") not in {"DAY", "WEEK", "MONTH", "QUARTER"}:
            raise ContractError("기간 그룹화가 올바르지 않습니다.")
    elif "group_by" in args:
        raise ContractError("이 도구는 group_by를 받지 않습니다.")
    if "recipient_type" in args and args["recipient_type"] not in {"PLATFORM", "MERCHANT"}:
        raise ContractError("정산 수령 구분이 올바르지 않습니다.")
    if tool == "anomalies" and "merchant_id" in args and "platform_id" not in args:
        raise ContractError("입점사 이상징후 조회에는 플랫폼 코드가 필요합니다.")
    for key in ("platform_id", "merchant_id", "industry", "pg_id"):
        if key in args and (type(args[key]) is not str or not args[key].strip()):
            raise ContractError("빈 필터 값은 허용되지 않습니다.")
    return args


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 실제 DB 접속 없이 검증된 읽기 전용 분석 계획만 Mock 결과로 반환한다.
def execute_mock(response: str | dict, authorize=None) -> dict:
    parsed = parse_response(response)
    if parsed["intent"] != "tool_call":
        return {"mock": True, "source": "MOCK_NOT_DB", "request": parsed, "result": None}
    if authorize is not None and not authorize(parsed["tool"], parsed["arguments"]):
        raise ContractError("도구 실행 권한이 없습니다.")
    return {"mock": True, "source": "MOCK_NOT_DB", "request": parsed,
            "result": {"status": "MOCK_ONLY", "values": None}}
