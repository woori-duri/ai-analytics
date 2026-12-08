# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 사용자와 인가 범위에 묶인 대화 토큰으로 직전 분석의 대상·기간·순위를 이어준다.
import base64
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import hmac
import json
import re
from secrets import token_urlsafe
from time import time

from analytics.financial_agent import ENTITY_FIELDS, QUESTION_PERIOD, aggregate_fields

CONTEXT_TTL_SECONDS = 1800
MAX_RANKED_TARGETS = 10
ENTITY_REFERENCE = re.compile(
    r"(?:그|해당|같은|앞서\s*(?:본|분석한)|방금\s*(?:본|분석한)|이전)\s*(플랫폼|입점사|업종|대상|기업)|"
    r"(?:그중|그\s*중|이\s*중|위\s*순위|앞선\s*순위|방금\s*결과)"
)
PERIOD_REFERENCE = re.compile(r"(?:같은|동일한|아까\s*그|방금\s*본|앞서\s*본|그|해당)\s*기간|이전과\s*(?:같은|동일한)\s*조건")
FOLLOW_UP = re.compile(r"^\s*(?:그럼|그러면|이어서)\b|(?:도|만)\s*(?:보여|알려|분석|확인|예측)")
RANK_WORDS = {"첫": 1, "첫째": 1, "두": 2, "둘째": 2, "세": 3, "셋째": 3}
ORDINAL = re.compile(r"(\d{1,3})\s*(?:위|번째)|(" + "|".join(RANK_WORDS) + r")\s*번째|\b(첫째|둘째|셋째)\b")
RANK_REFERENCE = re.compile(r"(?:그\s*중|이\s*중|위\s*순위|앞선\s*순위)")
WHOLE_SCOPE = re.compile(r"전체(?:의)?\s*(?:업종|플랫폼|입점사|결제|거래|범위|통계|매출)")
REFERENCE_WORDS = {"플랫폼": "platform_id", "기업": "platform_id", "입점사": "merchant_id", "업종": "industry"}


@dataclass(frozen=True)
class FollowUp:
    target: dict[str, str] | None = None
    period: dict[str, str] | None = None
    message: str | None = None


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 학습 계약대로 단일 업종명에서 코드로 매핑하고 충돌한 이름은 코드로만 전달한다.
def planner_industry_map(code_to_name):
    by_name = defaultdict(set)
    for code, name in code_to_name.items():
        if name:
            by_name[name].add(code)
    aliases = {
        name: next(iter(codes))
        for name, codes in by_name.items()
        if len(codes) == 1 and (name not in code_to_name or name in codes)
    }
    represented = set(aliases.values())
    return {**aliases, **{code: code for code in code_to_name if code not in represented}}


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 대화 상태의 서명에 중계 서버가 인증한 사용자, 역할 및 인가 범위를 묶는다.
def sign_context(key, user, role, scope, payload):
    binding = json.dumps([user, role, scope.model_dump(exclude_none=True)], sort_keys=True, separators=(",", ":"))
    return hmac.new(key.encode(), b"analytics-chat-context/v1\0" + binding.encode() + b"\0" + payload.encode(), sha256).hexdigest()


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 서명과 만료 시각이 유효한 대화 토큰만 복원한다.
def read_context(token, key, user, role, scope):
    if not re.fullmatch(r"[A-Za-z0-9_=-]+\.[0-9a-f]{64}", token):
        return None
    body, _, signature = token.partition(".")
    if not hmac.compare_digest(
        signature.encode(), sign_context(key, user, role, scope, body).encode(),
    ):
        return None
    try:
        context = json.loads(base64.urlsafe_b64decode(body))
        if context["expires"] > time():
            return context
    except (ValueError, TypeError, KeyError):
        pass
    return None


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 지칭 표현에 해당하는 이전 대상이나 순위를 확정하고 모호한 경우 확인을 요청한다.
def follow_up(question, context, *, explicit_target=False):
    entity = ENTITY_REFERENCE.search(question)
    same_period = PERIOD_REFERENCE.search(question)
    rank_reference = RANK_REFERENCE.search(question)
    ordinal = ORDINAL.search(question) if rank_reference else None
    if not ordinal:
        candidate = ORDINAL.match(question.lstrip())
        if candidate and re.match(r"\s*(?:의|플랫폼|업종|입점사)", question.lstrip()[candidate.end():]):
            ordinal = candidate
    metrics, groups = aggregate_fields(question)
    implicit = bool(context and (
        FOLLOW_UP.search(question) or re.search(r"동일한 조건|같은 조건|다시\s*(?:조회|분석)|"
                                               r"(?:직전|이전)\s*기간과\s*비교", question)
        or (metrics and not groups and re.search(r"얼마|어때|어떻게|예측|전망", question))
    ))
    if not (entity or same_period or implicit or ordinal):
        return FollowUp()
    if context is None:
        return FollowUp(message="이어갈 분석이 없습니다. 조회할 대상과 기간을 알려주세요.")

    focus = context.get("focus")
    if ordinal or rank_reference:
        rank = context.get("ranking")
        if not ordinal or rank is None:
            return FollowUp(message="이전 순위에서 조회할 순번을 알려주세요.")
        number, word, bare = ordinal.groups()
        position = int(number) if number else RANK_WORDS[word or bare]
        targets = rank["targets"]
        if not 1 <= position <= len(targets) or targets[position - 1] is None:
            return FollowUp(message="이전 순위에서 대상을 하나로 확인할 수 없습니다. 순번이나 대상 코드를 지정해 주세요.")
        focus = {"target": targets[position - 1], "period": rank.get("period")}

    target = None
    if implicit and not entity and not ordinal and not explicit_target and WHOLE_SCOPE.search(question):
        target = {}
    elif entity or ordinal or ((implicit or same_period) and not explicit_target):
        if focus is None or focus.get("target") is None:
            return FollowUp(message="직전 분석에 대상이 여러 개 있습니다. 이어서 분석할 대상을 알려주세요.")
        target = focus["target"]
        requested_kind = REFERENCE_WORDS.get(entity[1]) if entity else None
        if requested_kind and requested_kind not in target:
            return FollowUp(message="이전 결과에서 해당 유형의 대상을 하나로 확인할 수 없습니다. 대상 코드를 알려주세요.")
    period = focus.get("period") if focus else None
    historical_question = re.sub(r"(?:향후|앞으로|다음|미래)\s*\d+\s*일(?:간|동안)?", "", question)
    explicit_period = QUESTION_PERIOD.search(PERIOD_REFERENCE.sub("", historical_question))
    if same_period and period is None and not explicit_period:
        return FollowUp(message="이전 분석의 기간을 하나로 확인할 수 없습니다. 조회 기간을 알려주세요.")
    if explicit_period:
        period = None
    elif focus and focus.get("ambiguous_period") and not re.search(r"예측|전망", question):
        return FollowUp(message="이전 분석의 기간이 여러 개입니다. 이어서 조회할 기간을 알려주세요.")
    return FollowUp(target, period)


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 실제 성공한 도구의 조회 조건과 정렬 결과에서 다음 질문에 사용할 최소 문맥을 추출한다.
def next_context(graph, previous, *, continued=None):
    if graph.get("response", {}).get("status") not in ("success", "partial"):
        return None
    results = [item for item in graph.get("results", []) if item["status"] == "READY"]
    scopes = {}
    ranks = []
    periods = {}
    for item in results:
        args = item["arguments"]
        selected = args.get("filters", args)
        entity = {key: selected[key] for key in ENTITY_FIELDS if key in selected}
        period = {key: selected[key] for key in ("start_date", "end_date") if key in selected} or None
        if period:
            periods[tuple(period.values())] = period
        result = item["result"]
        groups = set(result.get("group_by", [])) if item["tool"] == "dynamic_analysis" else set()
        if entity or not groups:
            scopes[tuple(entity.items())] = entity
        if not groups:
            continue
        sort_by = result.get("sort_by")
        if groups - set(ENTITY_FIELDS) or not sort_by:
            continue
        targets = []
        rows = result["data"]
        for index, row in enumerate(rows[:MAX_RANKED_TARGETS]):
            value = row.get(sort_by)
            target = {**entity, **{key: row[key] for key in groups if isinstance(row.get(key), str)}}
            adjacent = rows[max(0, index - 1):index] + rows[index + 1:index + 2]
            tied = any(neighbor.get(sort_by) == value for neighbor in adjacent)
            targets.append(target if value is not None and not tied and groups <= target.keys() else None)
        if targets:
            ranks.append({"targets": targets, "period": period})
    ranking = ranks[0] if len(ranks) == 1 else None
    target = next(iter(scopes.values())) if len(scopes) == 1 else None
    if ranking and len(ranking["targets"]) == 1 and ranking["targets"][0] is not None:
        selected = ranking["targets"][0]
        if all(all(selected.get(key) == value for key, value in scope.items()) for scope in scopes.values()):
            target = selected
    if not periods and continued and continued.period:
        periods[tuple(continued.period.values())] = continued.period
    focus = {
        "target": target,
        "period": next(iter(periods.values())) if len(periods) == 1 else None,
        "ambiguous_period": len(periods) > 1,
    }
    conversation = previous["conversation"] if previous else token_urlsafe(18)
    if not ranks and previous and continued and (continued.target is not None or continued.period is not None):
        ranking = previous.get("ranking")
    return {"conversation": conversation, "focus": focus, "ranking": ranking}


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 승인된 대화 문맥을 제한 시간과 함께 브라우저에 전달할 토큰으로 인코딩한다.
def write_context(context, key, user, role, scope):
    state = {**context, "expires": int(time()) + CONTEXT_TTL_SECONDS}
    body = base64.urlsafe_b64encode(json.dumps(state, ensure_ascii=False, separators=(",", ":")).encode()).decode()
    return body + "." + sign_context(key, user, role, scope, body)
