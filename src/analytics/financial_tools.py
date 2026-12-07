# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 인가된 정보계 데이터로 금융 Tool 9개를 실행한다.
from datetime import date, timedelta
from functools import partial
import re

import pandas as pd
from langchain_core.tools import StructuredTool

from analytics import report_models as models
from analytics import transaction_statistics as stats
from analytics.api.reports import Period, filters, report_cursor, select, utc_window
from analytics.financial_contract import SCHEMAS
from analytics.transaction_preprocessing import COMMON_COLUMNS, snapshot_transactions

ENTITIES = ("industry", "platform_id", "merchant_id")
MODEL_TOOLS = {
    "analyze_merchant_clusters": models.get_merchant_report,
    "analyze_payment_clusters": models.get_payment_report,
    "find_association_rules": partial(models.get_association_report, include_empty=True),
}
METRICS = {
    "transaction_count": ("transaction_key", "size"),
    "payment_amount_sum": ("payment_amount", "sum"),
    "payment_amount_mean": ("payment_amount", "mean"),
    "cancel_amount_sum": ("cancel_amount", "sum"),
    "merchant_count": ("merchant_pair", "nunique"),
    "platform_count": ("platform_id", "nunique"),
}


# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 승인일과 취소일로 필요한 결제만 조회하고 범위 및 행 한도를 적용한다.
def facts(scope, period, *, include_cancellations=False):
    where = filters(scope, period)
    with report_cursor() as cursor:
        if include_cancellations:
            columns = ", ".join(
                "CAST(payment_record_id AS CHAR) AS transaction_key" if name == "transaction_key" else name
                for name in COMMON_COLUMNS
            )
            low, high = utc_window(period)
            rows = select(
                cursor, "analytics_payment", columns, where,
                "payment_date BETWEEN %s AND %s OR (canceled_at >= %s AND canceled_at < %s)",
                (period.start_date, period.end_date, low, high), f"LIMIT {models.MAX_PAYMENTS + 1}",
            )
        else:
            rows = models.read_payments(cursor, where, period.start_date, period.end_date)
    frame, failure = models.standardize_report_rows(rows)
    if frame is not None and not frame.empty and (
        not frame["transaction_key"].is_unique
        or not frame["payment_at"].dt.normalize().eq(frame["payment_date"]).all()
        or not frame["payment_amount"].ge(0).fillna(False).all()
        or not frame["cancel_amount"].between(0, frame["payment_amount"]).fillna(False).all()
        or not (frame["canceled_at"].isna() | frame["canceled_at"].ge(frame["payment_at"])).all()
    ):
        return None, "INVALID_TRANSACTION_DATA"
    return frame, failure


# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 학습된 지표를 집계하고 필요 시 동일 결제 집단의 취소건수와 취소율을 계산한다.
def grouped(frame, keys, metrics):
    frame = frame.assign(
        merchant_pair=pd.Series(
            list(zip(frame["platform_id"], frame["merchant_id"])), index=frame.index, dtype=object,
        ).where(frame["merchant_id"].notna()),
        canceled=frame["canceled_at"].notna().astype(int),
    )
    aggregations = {
        name: pd.NamedAgg(*METRICS[name]) for name in metrics
    }
    aggregations.update(cancel_count=pd.NamedAgg("canceled", "sum"), denominator=pd.NamedAgg("canceled", "size"))
    if keys:
        result = frame.groupby(keys, dropna=False, observed=True).agg(**aggregations).reset_index()
    else:
        result = pd.DataFrame([{
            name: frame[agg.column].agg(agg.aggfunc) for name, agg in aggregations.items()
        }])
    denominator = result.pop("denominator")
    result["cancel_rate"] = result["cancel_count"].div(denominator.where(denominator.ne(0)))
    return result


# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 동적 분석 필터, 그룹별 취소 지표 및 이전 기간 비교를 적용한다.
def dynamic(scope, arguments, question, as_of):
    selected = arguments["filters"].model_dump(mode="json", exclude_none=True)
    period = Period.model_validate(selected)
    keys, metrics = list(arguments["group_by"]), list(arguments["metrics"])
    # 질문에 명시된 범주별 비교는 기존 그룹화 컬럼을 사용한다.
    for label, key in (("업종", "industry"), ("플랫폼", "platform_id")):
        if re.search(label + r"\s*별", question) and key not in keys:
            keys.append(key)
    if len(keys) > 3:
        return models.unavailable("TOO_MANY_GROUPS")

    cancel_requested = bool(re.search(r"취소\s*(?:율|건|비율)", question))
    comparison = bool(re.search(r"(?:직전|이전|전기)\s*(?:동일\s*)?기간|전기\s*대비", question))
    detail = {
        name: value for name, value in selected.items()
        if name not in {*ENTITIES, "start_date", "end_date"}
    }

    def load(period, cutoff):
        frame, failure = facts(scope, period)
        if failure or frame.empty:
            return None, failure
        frame = snapshot_transactions(frame, as_of=pd.Timestamp(cutoff + timedelta(days=1)))
        for name, value in detail.items():
            frame = frame.loc[frame[name].eq(value).fillna(False)]
        return (grouped(frame, keys, metrics) if not frame.empty else None), None

    compare_groups = comparison and "payment_date" not in keys
    current, failure = load(period, period.end_date if compare_groups else as_of)
    if failure:
        return models.unavailable(failure)
    if current is None:
        return {"status": "NO_DATA"}
    sort_by = arguments.get("sort_by")
    descending = arguments["descending"]
    if cancel_requested and re.search(r"높은|낮은|상위|하위|순위", question):
        sort_by = "cancel_rate" if re.search(r"취소\s*(?:율|비율)", question) else "cancel_count"
        descending = not bool(re.search(r"낮은|하위|오름차순", question))
    output_metrics = metrics + (["cancel_count", "cancel_rate"] if cancel_requested else [])
    output = current[keys + output_metrics].copy()
    notes = []
    previous_period = None
    if cancel_requested:
        notes.append("취소율은 선택된 결제 중 데이터 기준일까지 취소된 결제 비율입니다.")
    if compare_groups:
        days = (period.end_date - period.start_date).days + 1
        previous_period = period.model_copy(update={
            "start_date": period.start_date - timedelta(days=days),
            "end_date": period.start_date - timedelta(days=1),
        })
        # 각 결제 집단에 해당 기간 종료일까지 동일한 관측 규칙을 사용한다.
        previous, previous_failure = load(previous_period, previous_period.end_date)
        if previous_failure:
            return models.unavailable(previous_failure)
        for metric in output_metrics:
            output[metric + "_previous"] = float("nan")
        if previous is not None:
            output = output.drop(columns=[metric + "_previous" for metric in output_metrics])
            previous = previous[keys + output_metrics].rename(
                columns={metric: metric + "_previous" for metric in output_metrics}
            )
            output = output.merge(previous, on=keys, how="left") if keys else output.join(previous)
        for metric in output_metrics:
            baseline = output[metric + "_previous"]
            output[metric + "_change_ratio"] = (output[metric] - baseline).div(baseline.where(baseline.ne(0)))
        if cancel_requested:
            notes[0] = "기간 비교의 취소율은 각 기간 종료일까지 취소된 결제의 비율입니다."
        notes.append("전기 지표가 없거나 0이면 증감률을 표시하지 않습니다.")
    elif comparison:
        notes.append("일자별 그룹에는 전기 대비 증감률을 제공하지 않습니다.")
    if sort_by:
        output = output.sort_values(sort_by, ascending=not descending, kind="stable")
    limit = arguments["limit"]
    return {
        "status": "READY", "data": output.head(limit), "truncated": len(output) > limit,
        "group_by": keys, "metrics": output_metrics, "notes": notes,
        "metadata": {"start_date": period.start_date, "end_date": period.end_date,
                     "previous_start_date": previous_period.start_date if previous_period else None,
                     "previous_end_date": previous_period.end_date if previous_period else None},
    }


# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 승인·취소 통계와 직전 동일 기간의 실측 결과를 계산한다.
def statistics(name, scope, period, interval, question):
    comparison = name == "compare_periods"
    query = period
    if comparison:
        previous, _ = stats.get_comparison_period(period.start_date, period.end_date)
        query = period.model_copy(update={"start_date": previous.date()})
    frame, failure = facts(scope, query, include_cancellations=True)
    if failure:
        return models.unavailable(failure)
    if frame.empty:
        return {"status": "NO_DATA"}
    start, end = period.start_date, period.end_date
    paid = frame["payment_date"]
    canceled = frame["canceled_at"].dt.normalize()
    mask = paid.between(pd.Timestamp(start), pd.Timestamp(end)) | canceled.between(pd.Timestamp(start), pd.Timestamp(end))
    if not mask.any():
        return {"status": "NO_DATA"}
    if comparison:
        previous_start = pd.Timestamp(query.start_date)
        previous_end = pd.Timestamp(start - timedelta(days=1))
        prior_events = paid.between(previous_start, previous_end) | canceled.between(previous_start, previous_end)
        if not prior_events.any():
            # 기존 비교 함수의 관측 범위 검증으로 미관측 전기를 결측으로 유지한다.
            data = stats.compare_kpi(frame, start, end, coverage_start=start)
        else:
            data = stats.compare_kpi(frame, start, end, coverage_start=query.start_date)
    elif name == "get_transaction_trend":
        data = stats.calculate_trend(frame, start, end, period=interval)
    else:
        data = stats.calculate_kpi(frame, start, end)
        if re.search(r"취소\s*(?:율|비율)", question):
            cohort = frame.loc[paid.between(pd.Timestamp(start), pd.Timestamp(end))]
            before_end = cohort["canceled_at"].lt(pd.Timestamp(end + timedelta(days=1)))
            data["cancel_rate"] = float(before_end.mean()) if not cohort.empty else None
            return {
                "status": "READY", "data": data,
                "notes": ["취소율은 분석 기간 결제 중 같은 기간 종료일까지 취소된 결제 비율입니다."],
            }
    return {"status": "READY", "data": data}


# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 검증된 도구 호출을 기존 통계·모델 함수에 연결한다.
def execute(name, scope, as_of, question, **arguments):
    if name == "dynamic_analysis":
        return dynamic(scope, arguments, question, as_of)
    if name == "forecast_transactions":
        origin = date.fromisoformat(str(arguments.get("origin_date") or as_of))
        horizon = arguments["horizon"]
        period = models.ForecastPeriod(
            start_date=max(date(1700, 1, 1), origin - timedelta(days=27)), end_date=origin,
            horizon=horizon, **{key: arguments[key] for key in ENTITIES if key in arguments},
        )
        result = models.get_forecast_report(period, scope).model_dump(mode="json")
        if result["status"] != "READY":
            return result
        if arguments.get("origin_date") and result["metadata"]["through"] != origin.isoformat():
            return {"status": "NO_DATA", "reason": "ORIGIN_NOT_OBSERVED"}
        # 각 범위의 수준을 한 번만 표시해 전체·업종·플랫폼 합산 중복을 피한다.
        where = filters(scope, period)
        level = "platform" if "platform_id" in where else "industry" if "industry" in where else "total"
        result["data"] = [row for row in result["data"] if row["level"] == level]
        return result if result["data"] else {"status": "NO_DATA"}
    period = Period.model_validate(arguments)
    if name == "detect_anomalies":
        return models.get_anomaly_report(period, scope, family=arguments["anomaly_type"]).model_dump(mode="json")
    if name in MODEL_TOOLS:
        return MODEL_TOOLS[name](period, scope).model_dump(mode="json")
    return statistics(name, scope, period, arguments.get("period", "daily"), question)


def registry(scope, as_of, question):
    return {
        name: StructuredTool.from_function(
            func=partial(execute, name, scope, as_of, question), name=name,
            description=name, args_schema=schema,
        )
        for name, schema in SCHEMAS.items()
    }
