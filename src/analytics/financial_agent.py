# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 금융 질문의 지표별 비교 조건과 결과 참조를 검증하고 인가된 범위에서 도구를 실행한다.
# 담당자: 최윤하 | 날짜: 2026-12-10 | 기능: 추천 질문에서 원격 추론이 실패하면 검증된 로컬 분석 계획을 실행한다.
# 담당자: 최윤하 | 날짜: 2026-12-10 | 기능: 로컬 분석 계획으로 전환한 요청을 구분한다.
import json
import logging
import re
from calendar import monthrange
from copy import deepcopy
from datetime import date, timedelta
from time import perf_counter
from typing import get_args, TypedDict
from urllib.request import Request, urlopen

from langgraph.graph import END, START, StateGraph

from analytics.db import analysis_deadline
from analytics.financial_contract import AnalysisToolCall, MetricName, VisualizationType

# FinancialChat.jsx의 추천 질문 전문과 대응한다.
PRESET_QUESTIONS = frozenset({
    "최근 30일간 직전 기간 대비 결제금액 증가율이 가장 높은 플랫폼 3 곳을 찾아서 각각의 향후 30일간 결제금액을 예측하고 성장 추세를 비교해 줘.",
    "최근 7일 취소 비율이 가장 높은 플랫폼의 일별 결제 추이와 이상징후를 보여줘.",
    "최근 한 달 결제금액이 가장 크게 감소한 업종을 골라 일별 결제 추이와 향후 7일 전망을 보여줘.",
    "최근 30일간 결제금액 상위 2 개 업종을 찾아서 각 업종의 결제 패턴 군집과 연관규칙을 분석하고 결제 특성의 주요 차이점을 알려줘.",
})


def is_preset_question(question):
    return " ".join(question.split()) in PRESET_QUESTIONS


QUESTION_PERIOD = re.compile(
    r"\d{4}\s*[-./년]|\d{8}|\d{1,2}\s*[-./]\s*\d{1,2}\b|"
    r"\d{1,2}\s*월|\d+\s*(?:일|주|개월|년)\s*(?:부터|까지|전|후|간|동안)|\d\s*분기|"
    r"(?:최근|지난|이번|다음|금번)\s*(?:\d{1,3}\s*)?(?:영업일|개월|일|주|달|월|년|분기)|"
    r"올해|작년|재작년|내년|오늘|어제|내일|전월|당월|전년|금년|"
    r"전체\s*기간|(?<![가-힣])전\s*기간|데이터\s*전체|"
    r"\b(?:last|past|this|previous|next)\s+\w+|\b\d{1,2}\s+(?:days?|weeks?|months?|years?)\b",
    re.IGNORECASE,
)
DATE_TOKEN = r"\d{4}\s*(?:[-./]|년)\s*\d{1,2}\s*(?:[-./]|월)\s*\d{1,2}(?:\s*일)?"
ISO_RANGE = re.compile(rf"({DATE_TOKEN})\s*(?:[~～–—]|부터|(?<=\s)-(?=\s))\s*({DATE_TOKEN})")
ABSOLUTE_MONTH = re.compile(r"(\d{4})년\s*(\d{1,2})월(?!\s*\d+일)")
RELATIVE_PERIOD = re.compile(
    r"(?:최근|지난)\s*(\d{1,3}|한|두|세)\s*(개월|달|주|일)(?!\s*(?:전(?:부터|까지)?(?![가-힣])|부터|까지))"
    r"|(지난|이번)\s*(주|달|월)"
)
GROUP_WORDS = {
    "업종": "industry", "플랫폼": "platform_id", "입점사": "merchant_id",
    r"결제\s*수단": "payment_method", "카드사": "card_issuer",
    r"카드\s*(?:유형|종류)": "card_type",
}
METRIC_WORDS = {
    r"평균\s*(?:결제|승인)\s*(?:금액|액)": "payment_amount_mean", r"순\s*매출": "net_sales",
    r"취소\s*(?:율|비율)": "cancel_rate", r"취소\s*(?:금액|액)": "cancel_amount_sum",
    r"취소\s*건(?:수)?": "cancel_count", r"(?:결제|거래|승인)\s*건수|거래가\s*(?:가장\s*)?많": "transaction_count",
    r"(?:결제|승인)\s*(?:금액|액)|매출": "payment_amount_sum",
}
PREVIOUS = re.compile(r"(?:직전|이전|전기)\s*(?:동일\s*)?기간|전기\s*대비|(?:직전|이전)\s*\d+\s*(?:일|주|개월)")
# Existing Planner accepted 300 characters in a live compatibility check.
PLANNER_FEEDBACK_LIMIT = 300
PLAN_EXTENSION = (
    "맞춤 집계는 dynamic_analysis. metrics에 net_sales,cancel_count,cancel_rate 허용. "
    "comparison은 previous 또는 {start_date,end_date}. 정렬·조건 지표 접미사: _difference,_change_ratio. "
    "조건은 having:[{metric,operator,value}]."
)
REFERENCE_HINT = (
    "순위 결과의 후속 호출은 foreach:{call_index,group,limit} 사용, arguments의 대상 코드 생략."
)
GROUP_NAMES = {
    "업종": "industry", "플랫폼": "platform_id", "입점사": "merchant_id",
    "가맹점": "merchant_id", "카드사": "card_issuer",
    "카드유형": "card_type", "카드종류": "card_type", "결제수단": "payment_method",
}
GROUP_TOKEN = r"업종|플랫폼|입점사|가맹점|카드사|카드\s*(?:유형|종류)|결제\s*수단"
RANK = re.compile(r"(상위|하위|상단|하단|최고|최저)\s*(\d+|한|두|세|네|다섯)?")
RANK_WORD = re.compile(r"가장|순위|높은|낮은|많은|적은|큰|작은|내림차순|오름차순")
CHANGE = re.compile(r"증감률|증가율|감소율|변화율|성장률|등락률|증가액|감소액|증감액|차이|변했|바뀌|(?:많이|크게)\s*(?:증가|감소|떨어|늘)")
DIRECTION = re.compile(
    r"(?P<down>(?:감소|하락)(?:한|했|하|(?=[\s,.]))|줄(?:어|었|고)|떨어(?:진|졌|지)|낮아)|"
    r"(?P<up>(?:증가|상승)(?:한|했|하|(?=[\s,.]))|늘(?:어|었|고)|오(?:른|르|랐)|높아)"
)
THRESHOLD = re.compile(r"([+-]?\d[\d,]*(?:\.\d+)?)\s*(억|만|천)?\s*(원|건|%)\s*(이상|이하|초과|미만)")
TOOL_MENTIONS = re.compile(
    r"(?P<forecast>예측|전망)|(?P<anomaly>이상\s*(?:징후|경보|탐지|치))|"
    r"(?P<trend>추이|(?:일별|주별|월별)\s*(?:결제|거래|승인))|"
    r"(?P<clusters>군집|클러스터)|(?P<association>연관\s*(?:규칙|분석))|"
    r"(?P<stats>기본\s*(?:결제\s*)?통계|(?:결제|거래|승인)\s*(?:실적|특성))"
)
FOLLOW_TOOLS = {
    "forecast": "forecast_transactions", "anomaly": "detect_anomalies",
    "trend": "get_transaction_trend", "clusters": "analyze_payment_clusters",
    "association": "find_association_rules", "stats": "get_statistics",
}
SELECTION_LINK = re.compile(
    rf"(?:찾(?:아서|아|고|은\s*뒤|은\s*후)|선별(?:해서|해|한\s*뒤)?|"
    rf"골라(?:서)?|고른\s*(?:뒤|후)|추린\s*(?:뒤|후)|뽑(?:아|은\s*뒤)|(?:{GROUP_TOKEN})\s*(?:들)?의)"
)
UNRESOLVED_SCOPE = re.compile(
    r"제외|빼고|삭제|수정해|변경해|추가해|다운로드|개인정보|주민등록|비밀번호|"
    r"(?:플랫폼|입점사|가맹점|업종)\s*(?:명\s*[:=]|코드|ID)|"
    r"(?:플랫폼|입점사|가맹점|업종)\s+\d+(?!\d|\s*(?:개|곳|위|건))|"
    r"(?<![\w-])[A-Z][A-Z0-9]*-[A-Z0-9_-]+(?![\w-])"
)


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 지원하는 날짜 표현을 질문에 나타난 순서와 함께 달력 범위로 변환한다.
def question_windows(question, as_of, *, positions=False):
    windows = []
    covered = []
    for match in ISO_RANGE.finditer(question):
        start, end = (date(*map(int, re.findall(r"\d+", token))) for token in match.groups())
        windows.append((match.start(), {"start_date": start.isoformat(), "end_date": end.isoformat()}))
        covered.append(match.span())
    for match in ABSOLUTE_MONTH.finditer(question):
        if any(low <= match.start() < high for low, high in covered):
            continue
        year, month = map(int, match.groups())
        start = date(year, month, 1)
        end = date(year, month, monthrange(year, month)[1])
        windows.append((match.start(), {"start_date": start.isoformat(), "end_date": end.isoformat()}))
    for match in RELATIVE_PERIOD.finditer(question):
        if any(low <= match.start() < high for low, high in covered):
            continue
        count, unit, calendar_period, calendar_unit = match.groups()
        end = as_of
        if count:
            count = {"한": 1, "두": 2, "세": 3}.get(count, count)
            count = int(count)
            unit = "개월" if unit == "달" else unit
            if not 1 <= count <= {"일": 366, "주": 52, "개월": 12}[unit]:
                raise ValueError("조회 기간이 범위를 벗어났습니다.")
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
        windows.append((match.start(), {"start_date": start.isoformat(), "end_date": end.isoformat()}))
    windows.sort(key=lambda item: item[0])
    return windows if positions else [window for _, window in windows]


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 질문에 명시된 집계 지표와 그룹을 언급 순서대로 추출한다.
def aggregate_fields(text):
    matches = []
    occupied = []
    for pattern, metric in METRIC_WORDS.items():
        for match in re.finditer(pattern, text):
            if not any(match.start() < end and start < match.end() for start, end in occupied):
                matches.append((match.start(), metric))
                occupied.append(match.span())
    groups = [GROUP_NAMES[re.sub(r"\s+", "", item.group())] for item in re.finditer(GROUP_TOKEN, text)]
    return list(dict.fromkeys(metric for _, metric in sorted(matches))), list(dict.fromkeys(groups))


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 지정 구간의 후속 분석 목적을 기존 Tool 인자와 연결한다.
def mentioned_calls(text, window):
    calls = []
    for mention in TOOL_MENTIONS.finditer(text):
        kind = mention.lastgroup
        name = FOLLOW_TOOLS[kind]
        arguments = dict(window)
        if kind == "forecast":
            horizon = re.search(r"(?:향후|앞으로|다음|미래)\s*(\d+)\s*일", text)
            arguments = {"horizon": int(horizon[1])} if horizon else {}
        if kind == "trend":
            arguments["period"] = "monthly" if "월별" in text else "weekly" if "주별" in text else "daily"
        if kind == "clusters" and re.search(r"(?:입점사|가맹점)\s*(?:특성|군집|클러스터)", text):
            name = "analyze_merchant_clusters"
        if not any(item["tool_name"] == name for item in calls):
            calls.append({"tool_name": name, "arguments": arguments})
    return calls


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 검증된 대화 대상과 기간이 있는 단순 후속 질문을 기존 조회 도구에 연결한다.
def contextual_calls(question, as_of, period):
    if UNRESOLVED_SCOPE.search(question) or re.search(
        r"상위|하위|가장|필터|카드|결제\s*수단|지역|시간대|주말|평일|승인된|취소된|"
        r"(?:업종|플랫폼|입점사|결제\s*상태)\s*별|제외|만으로|초과|이하|미만",
        question,
    ) or THRESHOLD.search(question):
        return None
    windows = question_windows(question, as_of)
    historical = re.sub(r"(?:향후|앞으로|다음|미래)\s*\d+\s*일(?:간|동안)?", "", question)
    if len(windows) > 2 or (not windows and QUESTION_PERIOD.search(historical)):
        return None
    metrics, _ = aggregate_fields(question)
    calls = mentioned_calls(question, (windows[0] if windows else period) or {})
    analysis = [call for call in calls if call["tool_name"] != "get_statistics"]
    comparing = bool(re.search(r"비교|대비|증감|차이|변화폭|(?:증가|감소)[율액폭]", question))
    if analysis:
        if comparing or len(windows) > 1 or len(analysis) != len(calls):
            return None
        if any(call["tool_name"] == "forecast_transactions" for call in analysis) and (
            set(metrics) - {"payment_amount_sum", "transaction_count"}
        ):
            return None
        if metrics and all(call["tool_name"] == "get_transaction_trend" for call in analysis):
            if set(metrics) - {"payment_amount_sum", "transaction_count", "payment_amount_mean",
                               "cancel_amount_sum", "cancel_count", "net_sales"}:
                return None
        return analysis if (windows or period or all(
            call["tool_name"] == "forecast_transactions" for call in analysis
        )) else None

    window = windows[0] if windows else period
    if not window:
        return None
    if comparing:
        if len(windows) > 1:
            return None
        if not PREVIOUS.search(question) and not re.search(r"전기|증감|변화폭|(?:증가|감소)[율액폭]", question):
            return None
        if not metrics:
            return [{"tool_name": "compare_periods", "arguments": dict(window)}]
        args = {"filters": dict(window), "group_by": [], "metrics": metrics, "comparison": "previous"}
        if re.search(r"증감액|증가액|감소액|변화폭|증감폭|차이", question):
            args["sort_by"] = metrics[0] + "_difference"
        elif re.search(r"증감률|증가율|감소율|변화율", question):
            args["sort_by"] = metrics[0] + "_change_ratio"
        return [{"tool_name": "dynamic_analysis", "arguments": args}]
    if len(windows) > 1:
        return None
    if metrics:
        # Keep the existing KPI presentation for current-period statistics when it
        # provides exactly the requested meaning. Dynamic aggregation supports a
        # requested comparison or a separately grouped metric.
        return [{"tool_name": "get_statistics", "arguments": dict(window)}]
    if re.search(r"다시\s*(?:조회|분석)", question):
        return [{"tool_name": "get_statistics", "arguments": dict(window)}]
    return calls or None


STATISTIC_FIELDS = {
    "payment_amount_sum": "gross_sales", "payment_amount_mean": "avg_payment_amount",
    "transaction_count": "transaction_count", "net_sales": "net_sales",
    "cancel_amount_sum": "cancel_sales", "cancel_count": "cancel_count", "cancel_rate": "cancel_rate",
}
FORECAST_METRICS = {"payment_amount_sum", "transaction_count"}


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 복원된 문맥보다 현재 질문의 지표와 분석 방법이 우선하는지 실행 전 확인한다.
def contextual_plan_matches(question, calls):
    metrics, _ = aggregate_fields(question)
    requested = set(metrics)
    methods = {call["tool_name"] for call in mentioned_calls(question, {})}
    tools = {call["tool_name"] for call in calls}
    if methods - {"get_statistics"} - tools:
        return False
    if not requested or methods - {"get_statistics", "get_transaction_trend", "forecast_transactions"}:
        return True
    comparing = bool(re.search(r"비교|대비|증감|차이|변화폭|(?:증가|감소)[율액폭]", question))
    if tools == {"forecast_transactions"}:
        return not comparing and requested <= FORECAST_METRICS
    covered = set()
    for call in calls:
        name, args = call["tool_name"], call["arguments"]
        if name == "dynamic_analysis" and bool(args.get("comparison")) == comparing:
            covered.update(args["metrics"])
        elif name == "get_statistics" and not comparing and not methods - {"get_statistics"}:
            covered.update(STATISTIC_FIELDS)
        elif name == "get_transaction_trend" and not comparing:
            covered.update(STATISTIC_FIELDS.keys() - {"cancel_rate"})
        elif name == "compare_periods" and comparing and not re.search(r"증감폭|변화폭|증감액|차이", question):
            covered.update(STATISTIC_FIELDS.keys() - {"cancel_rate"})
    return requested <= covered


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 조건이나 순위로 앞에서 선별한 대상을 뒤에서 분석하는 표현을 찾는다.
def selection_link(question):
    return next((match for match in SELECTION_LINK.finditer(question)
                 if RANK.search(question[:match.end()]) or RANK_WORD.search(question[:match.end()])
                 or re.search(r"\d+\s*위", question[:match.end()]) or DIRECTION.search(question[:match.end()])
                 or THRESHOLD.search(question[:match.end()])), None)


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 명시된 기간과 지표별 조건을 집계 계획과 결과 참조로 변환한다.
def grounded_calls(question, as_of, default):
    if UNRESOLVED_SCOPE.search(question):
        return None
    windows = question_windows(question, as_of, positions=True)
    if len(windows) > 1:
        separate = []
        for index, (start, window) in enumerate(windows):
            end = windows[index + 1][0] if index + 1 < len(windows) else len(question)
            calls = mentioned_calls(question[start:end], window)
            if len(calls) != 1 or calls[0]["tool_name"] == "forecast_transactions":
                break
            separate.extend(calls)
        if len(separate) == len(windows) and not re.search(r"대비|비교|증감", question):
            return separate

    link = selection_link(question)
    head = question[:link.end()] if link else question
    tail = question[link.end():] if link else ""
    metrics, groups = aggregate_fields(head)
    if not metrics and re.search(r"(?:결제|승인)\s*실적", head):
        metrics = ["payment_amount_sum", "transaction_count"]
    rank = RANK.search(head)
    ranked = bool(rank or RANK_WORD.search(head) or re.search(r"\b1\s*위", head))
    directions = list(DIRECTION.finditer(head))
    thresholds = list(THRESHOLD.finditer(head))
    grouped = bool(re.search(rf"(?:{GROUP_TOKEN})\s*별|교차", head))
    change = bool(CHANGE.search(head) or directions or re.search(r"성장률|증감률|증가율|감소율|변화율", tail))
    comparison = "previous" if PREVIOUS.search(head) or change else None
    explicit_comparison = len(windows) == 2 and bool(re.search(r"대비|비교|증감", head))
    qualifying = bool(ranked or directions or thresholds or grouped or change or explicit_comparison)
    if not (metrics and qualifying and (groups or comparison or thresholds or explicit_comparison)):
        return None
    if len(groups) > 3 or len(thresholds) > 1 or len(windows) > 2:
        return None
    if len(windows) == 2:
        if not explicit_comparison or any(start >= len(head) for start, _ in windows):
            return None
        first, second = (window for _, window in windows)
        period = max((first, second), key=lambda window: window["end_date"])
        between = head[windows[0][0]:windows[1][0]]
        if re.search(r"대비\s*$", between):
            period = second
        elif re.search(r"(?:의|을|를)\s*(?:(?:결제|승인)\s*(?:금액|액)을?\s*)?$", between):
            period = first
        comparison = first if period is second else second
    else:
        period = windows[0][1] if windows else default
    if not period:
        return None
    primary = metrics[0]
    suffix = "_change_ratio" if re.search(r"증감률|증가율|감소율|변화율|성장률|등락률", question) else "_difference"
    key = primary + suffix if comparison and change else primary
    args = {"filters": period, "group_by": groups, "metrics": metrics}
    if comparison:
        args["comparison"] = comparison
    descending = not bool(re.search(r"하위|하단|최저|낮은|적은|작은|오름차순", head))
    decline_rank = ranked and bool(re.search(r"(?:가장|많이|크게)\s*(?:감소|떨어|줄어)|감소율", head))
    if decline_rank:
        # A larger decline is a smaller signed change.
        descending = not descending
    count = None
    if rank and rank[2]:
        count = int({"한": "1", "두": "2", "세": "3", "네": "4", "다섯": "5"}.get(rank[2], rank[2]))
    elif match := re.search(r"(\d+|한|두|세|네|다섯)\s*(?:개|곳)", head):
        count = int({"한": "1", "두": "2", "세": "3", "네": "4", "다섯": "5"}.get(match[1], match[1]))
    elif re.search(r"가장|1\s*위|최고|최저", head):
        count = 1
    if ranked:
        args.update(sort_by=key, descending=descending)
        if count:
            args["limit"] = count
    if directions and re.search(r"또는|이거나|거나|혹은|둘\s*중", head):
        return None
    boundary = 0
    for direction in directions:
        clause_metrics, _ = aggregate_fields(head[boundary:direction.start()])
        if len(clause_metrics) != 1:
            return None
        args.setdefault("having", []).append({
            "metric": clause_metrics[0] + "_difference",
            "operator": "lt" if direction.lastgroup == "down" else "gt",
            "value": 0,
        })
        boundary = direction.end()
    if decline_rank and not directions:
        args["having"] = [{"metric": primary + "_difference", "operator": "lt", "value": 0}]
    if thresholds:
        number, scale, unit, operator = thresholds[0].groups()
        if (unit == "%") != (primary == "cancel_rate" or key.endswith("_change_ratio")):
            return None
        value = float(number.replace(",", "")) * {None: 1, "천": 1000, "만": 10000, "억": 100000000}[scale]
        args.setdefault("having", []).append({
            "metric": key, "operator": {"이상": "gte", "이하": "lte", "초과": "gt", "미만": "lt"}[operator],
            "value": value / (100 if unit == "%" else 1),
        })
    source = {"tool_name": "dynamic_analysis", "arguments": args}
    if not tail:
        if any(match.lastgroup != "stats" for match in TOOL_MENTIONS.finditer(head)):
            return None
        return [source]

    follow = mentioned_calls(tail, period)
    tail_metrics, breakdown = aggregate_fields(tail)
    if breakdown and re.search(r"별|이용\s*특성|구성|비중", tail):
        breakdown = [field for field in breakdown if field not in groups]
        if breakdown:
            follow.append({"tool_name": "dynamic_analysis", "arguments": {
                "filters": period, "group_by": breakdown,
                "metrics": ["transaction_count", "payment_amount_sum"],
            }})
    if not follow:
        args["metrics"] = list(dict.fromkeys(metrics + tail_metrics))
        return [source] if not TOOL_MENTIONS.search(tail) and not breakdown else None
    if len(groups) != 1 or groups[0] not in ("industry", "platform_id", "merchant_id"):
        return None
    if count is not None and not 1 <= count <= 5:
        return None
    if not (args.get("sort_by") or args.get("having")) or len(args.get("having", [])) > 5:
        return None
    for call in follow:
        call["foreach"] = {"call_index": 0, "group": groups[0], "limit": count or 5}
    return [source, *follow]


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 명시적으로 추출한 도구와 기간·집계 조건을 Planner 길이 제한에 맞춰 안내한다.
def grounded_hint(calls, available):
    lines = []
    for call in calls:
        name = call["tool_name"]
        args = call["arguments"]
        if name == "dynamic_analysis":
            parts = ["group_by=" + ",".join(args["group_by"]), "metrics=" + ",".join(args["metrics"])]
            for field in ("comparison", "sort_by", "limit"):
                if isinstance(args.get(field), (str, int)):
                    parts.append(f"{field}={args[field]}")
            if conditions := args.get("having"):
                parts.extend(f"having {c['metric']} {c['operator']} {c['value']:g}" for c in conditions)
        else:
            parts = [str(args[field]) for field in ("start_date", "end_date", "horizon") if field in args]
        if ref := call.get("foreach"):
            parts.append(f"foreach:0,{ref['group']},{ref['limit']}")
        lines.append(" ".join((name, *parts)))
    full = "질문 조건: " + "; ".join(lines)
    compact = "도구 순서: " + " → ".join(call["tool_name"] for call in calls)
    return full if len(full) <= available else compact if len(compact) <= available else ""


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 기존 맞춤형 계획에 질문에서 명확하게 확인할 수 있는 분석 조건을 보완한다.
def enrich_dynamic(args, question):
    groups = args.get("group_by", [])
    for word, field in GROUP_WORDS.items():
        if re.search(word + r"\s*별", question) and field not in groups:
            groups.append(field)
    args["group_by"] = groups
    if PREVIOUS.search(question):
        args.setdefault("comparison", "previous")
    if re.search(r"많이\s*(?:증가|감소)|증감률|증가율|감소율|증가액|감소액", question):
        args.setdefault("comparison", "previous")
    metric = next((field for word, field in METRIC_WORDS.items() if re.search(word, question)), None)
    if not metric:
        return
    metrics = args.get("metrics", [])
    if metric not in metrics:
        args["metrics"] = [*metrics, metric]
    rank = re.search(r"(상위|하위)\s*(\d+)\s*(?:개|곳|건)?", question)
    ascending = bool(re.search(r"가장\s*낮|하위|낮은|가장\s*많이\s*감소", question))
    if rank:
        args["limit"] = int(rank[2])
    if rank or re.search(r"가장|순위|높은|낮은", question):
        suffix = ""
        if args.get("comparison"):
            if re.search(r"증감률|증가율|감소율|성장률", question):
                suffix = "_change_ratio"
            elif re.search(r"증가액|감소액|증감액|많이\s*(?:증가|감소)", question):
                suffix = "_difference"
        if suffix or not args.get("sort_by") or metric in ("cancel_rate", "cancel_count"):
            args["sort_by"] = metric + suffix
            args["descending"] = not ascending
    if not args.get("having"):
        thresholds = list(re.finditer(r"([+-]?\d[\d,]*(?:\.\d+)?)\s*(억|만|천)?\s*(원|건|%)?\s*(이상|이하|초과|미만)", question))
        # Leave mixed-unit or multi-metric thresholds to the explicit Planner contract.
        if len(thresholds) == 1:
            number, scale, unit, operator = thresholds[0].groups()
            ratio = metric == "cancel_rate" or bool(re.search(r"증감률|증가율|감소율|성장률", question))
            matching_unit = unit == "%" if ratio else unit != "%"
            if matching_unit:
                suffix = "_change_ratio" if ratio and metric != "cancel_rate" else ""
                args["having"] = [{
                    "metric": metric + suffix,
                    "operator": {"이상": "gte", "이하": "lte", "초과": "gt", "미만": "lt"}[operator],
                    "value": float(number.replace(",", "")) * {None: 1, "천": 1000, "만": 10000, "억": 100000000}[scale]
                    / (100 if unit == "%" else 1),
                }]
    if args.get("comparison") and not args.get("having"):
        direction = re.search(r"(증가|감소)(?:한|했|하는)", question)
        if direction:
            args["having"] = [{
                "metric": metric + "_difference", "operator": "gt" if direction[1] == "증가" else "lt", "value": 0,
            }]


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 기존 두 도구 계획에서 명확한 순위·조건 대상의 후속 호출을 연결한다.
def bind_legacy_reference(calls, question):
    if len(calls) != 2 or calls[0]["tool_name"] != "dynamic_analysis" or any(call.get("foreach") for call in calls):
        return
    source, following = calls
    if following["tool_name"] not in (*PLATFORM_MODELS, "analyze_payment_clusters", "analyze_merchant_clusters"):
        return
    targets = re.findall(r"(업종|플랫폼|입점사)\s*(?:의|을|를|별로|각각)", question)
    target = GROUP_WORDS[targets[0]] if len(set(targets)) == 1 else None
    qualifier = re.search(r"(?:가장|상위|하위|증가한|감소한)", question)
    if not (target and qualifier):
        return
    arguments = source["arguments"]
    selected = following.get("arguments", {})
    if any(selected.get(field) is not None for field in reference_fields({"group": target})):
        return
    if target not in arguments["group_by"]:
        arguments["group_by"].append(target)
    rank = re.search(r"(?:상위|하위)\s*(\d+)", question)
    count = int(rank[1]) if rank else 5 if "각각" in question else 1
    if not (arguments.get("sort_by") or arguments.get("having")):
        return
    following["foreach"] = {"call_index": 0, "group": target, "limit": count}


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 명시 비교 기간을 기존 도구 인자에서 분리하고 조회 기간과 예측 일수를 정규화한다.
def normalize_recent_dates(raw, question, data_as_of, default_period=None):
    plan = json.loads(raw) if isinstance(raw, str) else deepcopy(raw)
    if plan.get("action") != "analyze":
        return plan
    calls = plan.get("tool_calls", [])
    windows = question_windows(question, date.fromisoformat(data_as_of))
    future = re.search(r"(?:향후|앞으로|다음)\s*(\d+)\s*일", question)
    historical_question = question[:future.start()] + question[future.end():] if future else question
    use_default = bool(default_period and not QUESTION_PERIOD.search(historical_question))
    history_calls = [call for call in calls if call.get("tool_name") != "forecast_transactions"]
    explicit_comparison = (
        len(windows) == 2 and len(history_calls) == 1
        and bool(re.search(r"비교|대비|증감", question))
    )
    ranges = list(ISO_RANGE.finditer(question)) if explicit_comparison else []
    baseline_first = len(ranges) == 2 and bool(re.fullmatch(
        r"\s*대비\s*", question[ranges[0].end():ranges[1].start()],
    ))
    grouping_requested = any(re.search(word + r"\s*별", question) for word in GROUP_WORDS)
    derived_requested = bool(re.search(r"증가액|감소액|증감액|증감률|증가율|감소율", question))
    if len(history_calls) == 1:
        call = history_calls[0]
        legacy_compare = call["tool_name"] == "compare_periods"
        if call["tool_name"] in ("get_statistics", "compare_periods") and (
            grouping_requested or (legacy_compare and (explicit_comparison or derived_requested))
        ):
            metrics = [field for word, field in METRIC_WORDS.items() if re.search(word, question)]
            selected = call.get("arguments", {})
            if legacy_compare and explicit_comparison:
                # The two periods come from the question. Keep these legacy
                # comparison aliases out of the current-period filters.
                selected = {key: value for key, value in selected.items() if key not in {
                    "comparison", "compare_start_date", "compare_end_date",
                    "previous_start_date", "previous_end_date",
                }}
            dynamic_args = {
                "filters": selected, "group_by": [],
                "metrics": metrics or ["payment_amount_sum", "transaction_count"],
            }
            if legacy_compare:
                dynamic_args["comparison"] = "previous"
            call.update(tool_name="dynamic_analysis", arguments=dynamic_args)
    dynamic_calls = [call for call in history_calls if call.get("tool_name") == "dynamic_analysis"]
    applied_windows = []
    period_text = RELATIVE_PERIOD.sub("", ABSOLUTE_MONTH.sub("", ISO_RANGE.sub("", historical_question)))
    normalize_single = len(windows) == 1 and not QUESTION_PERIOD.search(period_text)
    for call in calls:
        name = call.get("tool_name")
        args = call.setdefault("arguments", {})
        if name == "forecast_transactions":
            if future:
                args["horizon"] = int(future[1])
            if use_default or (future and "기준" not in question):
                args.pop("origin_date", None)
            continue
        selected = args.setdefault("filters", {}) if name == "dynamic_analysis" else args
        if explicit_comparison and name == "dynamic_analysis" and len(dynamic_calls) == 1:
            supplied = {key: selected.get(key) for key in ("start_date", "end_date")}
            if baseline_first:
                current = windows[1]
            elif supplied in windows:
                current = windows[windows.index(supplied)]
            elif re.search(r"대비", question):
                current = windows[1]
            else:
                # 기본 방향은 두 기간 중 나중 기간을 현재값으로 사용한다.
                current = max(windows, key=lambda window: window["end_date"])
            selected.update(current)
            args["comparison"] = next(window for window in windows if window is not current)
        elif normalize_single:
            selected.update(windows[0])
        elif use_default:
            selected.update(default_period)
        if name == "dynamic_analysis" and len(dynamic_calls) == 1:
            # 기존 계획 보완은 단일 기간 또는 명시된 비교에 한정한다.
            if len(windows) <= 1 or explicit_comparison:
                enrich_dynamic(args, question)
        applied_windows.append({key: selected.get(key) for key in ("start_date", "end_date")})
        if isinstance(args.get("comparison"), dict):
            applied_windows.append(args["comparison"])
    if len(windows) > 1 and history_calls and any(window not in applied_windows for window in windows):
        raise ValueError("질문의 조회 기간을 각 분석에 지정해야 합니다.")
    bind_legacy_reference(calls, question)
    if (any(call["tool_name"] in (*PLATFORM_MODELS, "analyze_payment_clusters") for call in calls)
            and re.search(r"(?:가장|상위|하위|증가한|감소한)[^.!?]{0,40}(?:업종|플랫폼|입점사)\s*의", question)
            and not any(call.get("foreach") for call in calls)):
        raise ValueError("선택한 대상을 후속 분석에서 참조해야 합니다.")
    return plan


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 인가 범위의 플랫폼과 입점사 식별자를 검사한다.
def build_entity_guard(frame, industry_map):
    # 식별자 유효성 검증이며 권한 검증을 대체하지 않는다.
    platforms = set(frame['platform_id'].dropna().astype(str))
    merchants = set(frame['merchant_id'].dropna().astype(str))
    industries = set(frame['industry'].dropna().astype(str))
    industry_aliases = {}
    for code, alias in industry_map.items():
        if alias != code:
            industry_aliases.setdefault(alias, set()).add(code)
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
        if any(len(codes) > 1 and alias in question for alias, codes in industry_aliases.items()):
            return "같은 이름의 업종이 여러 개 있습니다. 업종 코드를 알려주세요."
        merchant_codes = mentions(question, merchants) | set(
            re.findall(r"(?<![A-Za-z0-9_-])EX-M\d+(?![A-Za-z0-9_-])", question)
        )
        platform_codes = mentions(question, platforms) | set(
            re.findall(r"(?<![A-Za-z0-9_-])EX-P\d+(?![A-Za-z0-9_-])", question)
        )
        if re.search(r"(?:플랫폼|입점사)\s*명\s*[:=]", question) and not (merchant_codes or platform_codes):
            return "조회 범위에서 사용할 플랫폼·입점사 코드를 알려주세요."
        if merchant_codes - merchants or platform_codes - platforms:
            return "조회 범위에서 확인 가능한 플랫폼·입점사 코드를 입력해 주세요."
        if any(sum(code == merchant for _, code in pairs) != 1 for merchant in merchant_codes) and not platform_codes:
            return "입점사가 소속된 플랫폼 코드를 알려주세요."
        if any(sum((platform, merchant) in pairs for platform in platform_codes) > 1
               for merchant in merchant_codes):
            return "여러 플랫폼에 같은 입점사 코드가 있습니다. 각 입점사의 플랫폼을 지정해 주세요."
        return None

    def requested_entities(question):
        return {
            "platform_id": mentions(question, platforms),
            "merchant_id": mentions(question, merchants),
            "industry": mentions(question, industries) | {
                code for alias, codes in industry_aliases.items() if len(alias) > 1 and alias in question for code in codes
            },
        }

    def normalize(selected):
        industry = selected.get("industry")
        if industry not in industries and industry in industry_aliases:
            codes = industry_aliases[industry]
            if len(codes) == 1:
                selected["industry"] = next(iter(codes))
        merchant = selected.get("merchant_id")
        if merchant and not selected.get("platform_id"):
            candidates = {platform for platform, code in pairs if code == merchant}
            if len(candidates) == 1:
                selected["platform_id"] = next(iter(candidates))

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
            inherited = reference_fields(call.get("foreach"))
            for field in by_field:
                if selected.get(field) is not None or field not in inherited:
                    by_field[field].add(selected.get(field))
        for field, requested in requested_by_field.items():
            if requested and requested != by_field[field]:
                raise ValueError("질문에 지정된 대상 필터 누락 또는 불일치")

    return preflight, check, normalize, requested_entities


ENTITY_FIELDS = ("industry", "platform_id", "merchant_id")
PLATFORM_MODELS = ("forecast_transactions", "detect_anomalies")
MAX_TOOL_RUNS = 12
TOOL_BUDGET_SECONDS = 30


def reference_fields(reference):
    if not reference:
        return ()
    if reference["group"] == "merchant_id":
        return ("platform_id", "merchant_id")
    return (reference["group"],)


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 선행 집계의 검증된 그룹 행에서 제한된 수의 후속 조회 대상을 선택한다.
def resolve_targets(reference, source):
    if not source or source["status"] != "READY":
        return []
    fields = reference_fields(reference)
    targets = []
    seen = set()
    for row in source["result"]["data"]:
        key = tuple(row.get(field) for field in fields)
        if not all(isinstance(value, str) and value for value in key) or key in seen:
            continue
        sort_by = source["result"].get("sort_by")
        if sort_by and row.get(sort_by) is None:
            continue
        seen.add(key)
        targets.append(dict(zip(fields, key)))
        if len(targets) == reference["limit"]:
            break
    return targets


class RemotePlanner:
    def __init__(self, url, key, timeout=90):
        self.url, self.key, self.timeout = url.rstrip("/"), key, timeout

    # 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 기존 Bearer 인증과 요청 계약으로 Planner가 반환한 분석 계획을 읽는다.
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
    default_period: dict[str, str] | None
    industry_map: dict
    context_target: dict[str, str] | None
    context_resolved: bool
    contextual: list[dict] | None
    attempts: int
    feedback: str
    raw: str | dict
    grounded: list[dict] | None
    plan: dict
    results: list
    error: str
    response: dict
    verified_message: str
    planner_ms: float
    planner_calls: int
    used_local_plan: bool
    validation_ms: float
    tool_runs: int
    tools_ms: float
    answer_ms: float


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: Planner가 수용하는 길이로 안내를 조합하고 LangGraph 단계별 실행과 재시도 시간을 계측한다.
def build_agent(planner, registry, parse_plan, validate_call, safe_json, present, check_scope, entity_guard):
    def plan_node(state):
        attempts = state.get("attempts", 0) + 1
        elapsed = state.get("planner_ms", 0.0)
        planner_calls = state.get("planner_calls", 0)
        started = None
        fallback = None
        try:
            message = entity_guard[0](state["question"])
            if message:
                return {
                    "raw": {"action": "clarify", "message": message},
                    "attempts": attempts, "verified_message": message,
                }
            feedback = state.get("feedback", "")
            target = state.get("context_target")
            if target is not None:
                scope_hint = json.dumps(target, ensure_ascii=False) if target else "전체 조회 범위"
                feedback = f"{feedback}\n현재 질문에서 참조한 이전 분석 대상은 {scope_hint}입니다.".strip()
            default = state.get("default_period")
            if default and not QUESTION_PERIOD.search(state["question"]):
                feedback = (
                    f"{feedback}\n질문에 조회 기간이 없으면 "
                    f"{default['start_date']} ~ {default['end_date']}을 적용하세요. "
                    "예측의 경우 기준일을 생략하세요."
                ).strip()
            contextual = None
            if state.get("context_resolved") and target is not None:
                try:
                    contextual = contextual_calls(state["question"], date.fromisoformat(state["data_as_of"]), default)
                except ValueError:
                    pass
            grounded = None
            if target is None and not any(entity_guard[3](state["question"]).values()):
                try:
                    grounded = grounded_calls(state["question"], date.fromisoformat(state["data_as_of"]), default)
                except ValueError:
                    pass
            if grounded and is_preset_question(state["question"]):
                fallback = {
                    "raw": {"action": "analyze", "tool_calls": grounded, "visualizations": ["auto"]},
                    "grounded": grounded, "attempts": attempts, "used_local_plan": True,
                    "planner_calls": planner_calls, "planner_ms": elapsed,
                }
            if planner is None:
                return fallback or {"error": "추천 질문의 분석 계획을 구성할 수 없습니다.", "attempts": attempts}
            if grounded:
                hint = grounded_hint(grounded, PLANNER_FEEDBACK_LIMIT - len(feedback) - 1)
                feedback = "\n".join(filter(None, (feedback, hint)))
            elif re.search(r"비교|(?<![금])대비|증감|증가|감소|(?:이상|이하|초과|미만)\s*(?:인|인\s*대상)|상위|하위|가장|순위|각각", state["question"]):
                hints = (REFERENCE_HINT, PLAN_EXTENSION) if re.search(
                    r"예측|이상징후|군집", state["question"],
                ) else (PLAN_EXTENSION,)
                for hint in hints:
                    combined = "\n".join(filter(None, (feedback, hint)))
                    if len(combined) <= PLANNER_FEEDBACK_LIMIT:
                        feedback = combined
            started = perf_counter()
            planner_calls += 1
            raw = planner(state["question"], state["data_as_of"], state["industry_map"], feedback)
            return {"raw": raw, "grounded": grounded, "contextual": contextual, "attempts": attempts, "planner_calls": planner_calls, "used_local_plan": False,
                    "planner_ms": elapsed + (perf_counter() - started) * 1000}
        except Exception:
            if started is not None:
                elapsed += (perf_counter() - started) * 1000
                if fallback is not None:
                    return {**fallback, "planner_calls": planner_calls, "planner_ms": elapsed}
            return {"error": "LLM 추론 서버에 연결할 수 없거나 응답이 지연되었습니다.",
                    "attempts": attempts, "planner_calls": planner_calls, "planner_ms": elapsed}

    def validate_node(state):
        started = perf_counter()
        checked = validate_plan(state)
        elapsed = (perf_counter() - started) * 1000
        return {**checked, "validation_ms": state.get("validation_ms", 0.0) + elapsed}

    def validate_plan(state):
        try:
            question = state["question"]
            as_of = date.fromisoformat(state["data_as_of"])
            raw = state["raw"]
            try:
                draft = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                draft = None
            action = draft.get("action") if isinstance(draft, dict) else None
            grounded = state.get("grounded")
            dependent = grounded and any(call.get("foreach") for call in grounded)
            if action not in (None, "analyze") and not (action == "clarify" and dependent):
                grounded = None
            if grounded and isinstance(draft, dict):
                proposed = draft.get("tool_calls", [])
                if not isinstance(proposed, list):
                    proposed = []
                proposed = [entry for entry in proposed if isinstance(entry, dict)
                            and isinstance(entry.get("arguments", {}), dict)]
                if len(grounded) == 1 < len(proposed):
                    grounded = None
                # Entity scope comes from preflight and stated identifiers, never a model's
                # interpretation of a rank or period number as an entity identifier.
                for entry in proposed:
                    selected = entry.get("arguments", {})
                    for filters in (selected, selected.get("filters", {})):
                        if isinstance(filters, dict) and any(isinstance(value, str) and len(value) > 1 and not value.isdigit() and value in question
                               for key, value in filters.items()
                               if key in ("card_issuer", "payment_method", "card_type", "card_owner_type",
                                          "payment_status", "easy_pay_provider")):
                            grounded = None
                if grounded and proposed and grounded[0]["tool_name"] == proposed[0].get("tool_name") == "dynamic_analysis":
                    corrected = grounded[0]["arguments"]
                    original = proposed[0].get("arguments", {})
                    if original.get("group_by") == corrected["group_by"] and isinstance(original.get("metrics"), list):
                        corrected["metrics"] = list(dict.fromkeys(corrected["metrics"] + [
                            metric for metric in original["metrics"] if metric in get_args(MetricName)
                        ]))
            if action in ("analyze", "clarify") and state.get("contextual"):
                grounded = state["contextual"]
            if grounded:
                visuals = draft.get("visualizations", []) if isinstance(draft, dict) else []
                if isinstance(visuals, list):
                    visuals = [value for value in visuals if value in get_args(VisualizationType)][:5]
                else:
                    visuals = []
                plan = parse_plan({"action": "analyze", "tool_calls": grounded, "visualizations": visuals})
            else:
                plan = parse_plan(normalize_recent_dates(
                    raw, question, state["data_as_of"], state.get("default_period"),
                ))
            calls = []
            for index, call in enumerate(plan.tool_calls):
                args = validate_call(call)
                selected = args.get("filters", args)
                entity_guard[2](selected)
                target = state.get("context_target")
                if target is not None:
                    if "merchant_id" in target and call.tool_name in PLATFORM_MODELS:
                        return {"plan": {"action": "clarify"}, "verified_message":
                                "이 분석은 입점사 단위로 제공되지 않습니다. 플랫폼이나 업종을 지정해 주세요."}
                    if any(selected.get(field) != target.get(field) for field in ENTITY_FIELDS if field in selected):
                        raise ValueError("이전 분석 대상과 계획의 대상이 다릅니다.")
                    selected.update(target)
                    args = validate_call(call.model_copy(update={"arguments": args}))
                    selected = args.get("filters", args)
                for window in (selected, args.get("comparison")):
                    if not isinstance(window, dict):
                        continue
                    for field in ("start_date", "end_date", "origin_date"):
                        if window.get(field) and date.fromisoformat(window[field]) > as_of:
                            raise ValueError("분석 날짜는 데이터 기준일 이후일 수 없습니다.")
                if args.get("comparison") == "previous":
                    start, end = (date.fromisoformat(selected[field]) for field in ("start_date", "end_date"))
                    if (start - timedelta(days=(end - start).days + 1)).year < 1700:
                        raise ValueError("이전 기간이 조회 범위를 벗어났습니다.")
                check_scope(call.tool_name, args)
                entry = {"tool_name": call.tool_name, "arguments": args}
                if call.foreach:
                    reference = call.foreach.model_dump()
                    if reference["call_index"] >= index:
                        raise ValueError("앞선 호출만 참조할 수 있습니다.")
                    source = calls[reference["call_index"]]
                    if (source["tool_name"] != "dynamic_analysis" or source.get("foreach")
                            or reference["group"] not in source["arguments"]["group_by"]):
                        raise ValueError("독립 집계에서 지정한 그룹만 참조할 수 있습니다.")
                    if reference["group"] == "merchant_id" and call.tool_name in PLATFORM_MODELS:
                        return {"plan": {"action": "clarify"}, "verified_message":
                                "입점사 단위 예측과 이상징후 분석은 지원하지 않습니다. 플랫폼이나 업종을 지정해 주세요."}
                    source_args = source["arguments"]
                    group_fields = set(reference_fields(reference))
                    if set(source_args["group_by"]) - group_fields:
                        raise ValueError("결과 참조에 사용할 대상 단위로 선행 호출을 집계해야 합니다.")
                    for field in ENTITY_FIELDS:
                        inherited = source_args["filters"].get(field)
                        if inherited is not None and field not in group_fields:
                            if field == "merchant_id" and call.tool_name in PLATFORM_MODELS:
                                raise ValueError("입점사 범위를 가진 결과에는 플랫폼 모델을 적용할 수 없습니다.")
                            if selected.get(field, inherited) != inherited:
                                raise ValueError("선행 호출과 후속 호출의 범위가 다릅니다.")
                            selected[field] = inherited
                    if any(field in selected for field in reference_fields(reference)):
                        raise ValueError("결과 참조와 명시 대상이 충돌합니다.")
                    if not (source["arguments"].get("sort_by") or source["arguments"].get("having")):
                        raise ValueError("결과 참조에는 선행 호출의 정렬 또는 조건이 필요합니다.")
                    check_scope(call.tool_name, args)
                    entry["foreach"] = reference
                calls.append(entry)
            if calls:
                entity_guard[1](question, calls)
                if state.get("context_resolved") and not contextual_plan_matches(question, calls):
                    return {"plan": {"action": "clarify"}, "verified_message":
                            "요청하신 지표나 분석 방법으로 계산할 수 없습니다. 확인할 지표와 비교 조건을 알려주세요."}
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
        completed = {}
        seen = {}
        runs = 0
        deadline = started + TOOL_BUDGET_SECONDS
        for index, call in enumerate(state["plan"]["tool_calls"]):
            name, template = call["tool_name"], call["arguments"]
            reference = call.get("foreach")
            source = completed.get(reference["call_index"]) if reference else None
            targets = resolve_targets(reference, source) if reference else [{}]
            if not targets:
                status = "NO_DATA" if source and source["status"] in ("READY", "NO_DATA") else "UNAVAILABLE"
                results.append({"tool": name, "arguments": template, "status": status,
                                "result": {"reason": "NO_REFERENCE_TARGET"}})
                continue
            target_limit = None
            if reference and len(targets) == reference["limit"]:
                source_result = source["result"]
                if source_result.get("truncated") or len(source_result["data"]) > len(targets):
                    target_limit = reference["limit"]
            for target in targets:
                args = deepcopy(template)
                args.get("filters", args).update(target)
                key = (name, json.dumps(args, sort_keys=True))
                if key in seen:
                    item = seen[key]
                    if reference and not item.get("target"):
                        # Reuse the original execution and retain the new relationship in the response.
                        item.update(target=target, source_index=reference["call_index"])
                    completed[index] = item
                    continue
                try:
                    if runs >= MAX_TOOL_RUNS or perf_counter() >= deadline:
                        result = {"status": "UNAVAILABLE", "reason": "EXECUTION_BUDGET"}
                    else:
                        if reference:
                            args = validate_call(AnalysisToolCall(tool_name=name, arguments=args))
                            check_scope(name, args)
                            entity_guard[1]("", [{"arguments": args}])
                        runs += 1
                        deadline_token = analysis_deadline.set(deadline)
                        try:
                            result = safe_json(registry[name].invoke(args))
                        finally:
                            analysis_deadline.reset(deadline_token)
                        if perf_counter() >= deadline:
                            result = {"status": "UNAVAILABLE", "reason": "EXECUTION_BUDGET"}
                    status = result["status"]
                    if (status == "READY" and name == "get_statistics" and state.get("context_resolved")
                            and any(result["data"].get(STATISTIC_FIELDS.get(metric, "")) is None
                                    for metric in aggregate_fields(state["question"])[0])):
                        status, result = "NO_DATA", {"reason": "REQUESTED_METRIC_UNAVAILABLE"}
                except Exception:
                    logging.getLogger(__name__).warning("Financial tool execution failed: %s", name)
                    status, result = "UNAVAILABLE", {}
                item = {"tool": name, "arguments": args, "status": status, "result": result}
                if reference:
                    item.update(target=target, source_index=reference["call_index"], target_limit=target_limit)
                seen[key] = completed[index] = item
                results.append(item)
        return {"results": results, "tool_runs": runs, "tools_ms": (perf_counter() - started) * 1000}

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
