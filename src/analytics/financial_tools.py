# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 정보계 거래를 승인·취소 시점별로 집계하고 기존 머신러닝 리포트를 호출한다.
from datetime import date, timedelta
from functools import partial
from operator import eq, ge, gt, le, lt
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
# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 승인일과 취소일로 필요한 결제만 조회하고 범위 및 행 한도를 적용한다.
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


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 승인일과 취소일 기준 집계 및 원승인 집단의 취소율을 산출한다.
def grouped(frame, keys, period, detail):
    start, end = pd.Timestamp(period.start_date), pd.Timestamp(period.end_date)
    cutoff = end + pd.Timedelta(days=1)
    frame = snapshot_transactions(frame, as_of=cutoff)
    for name, value in detail.items():
        frame = frame.loc[frame[name].eq(value).fillna(False)]
    paid = frame["payment_date"].between(start, end)
    canceled = frame["canceled_at"].ge(start) & frame["canceled_at"].lt(cutoff)
    frame = frame.loc[paid | canceled].copy()
    if frame.empty:
        return None

    paid, canceled = paid.loc[frame.index], canceled.loc[frame.index]
    frame["merchant_pair"] = pd.Series(
        list(zip(frame["platform_id"], frame["merchant_id"])), index=frame.index, dtype=object,
    ).where(paid & frame["merchant_id"].notna() & frame["platform_id"].notna())
    frame["event_date"] = frame["payment_date"].where(paid, frame["canceled_at"].dt.normalize())
    frame["approved_amount"] = frame["payment_amount"].where(paid)
    frame["approved_platform"] = frame["platform_id"].where(paid)
    frame["paid"] = paid.astype(int)
    frame["event_cancel"] = canceled.astype(int)
    frame["event_cancel_amount"] = frame["cancel_amount"].where(canceled, 0)
    frame["cohort_cancel"] = (paid & frame["canceled_at"].notna()).astype(int)

    aggregations = {
        "transaction_count": ("paid", "sum"),
        "payment_amount_sum": ("approved_amount", "sum"),
        "payment_amount_mean": ("approved_amount", "mean"),
        "cancel_amount_sum": ("event_cancel_amount", "sum"),
        "cancel_count": ("event_cancel", "sum"),
        "merchant_count": ("merchant_pair", "nunique"),
        "platform_count": ("approved_platform", "nunique"),
        "cohort_cancel": ("cohort_cancel", "sum"),
    }
    if "payment_date" in keys:
        # 취소액과 순매출은 취소 발생일에, 취소율은 원승인일에 귀속한다.
        separate = frame.loc[paid & canceled & frame["payment_date"].ne(frame["canceled_at"].dt.normalize())].copy()
        frame.loc[separate.index, ["event_cancel", "event_cancel_amount"]] = 0
        separate["event_date"] = separate["canceled_at"].dt.normalize()
        separate[["paid", "cohort_cancel"]] = 0
        separate[["merchant_pair", "approved_amount", "approved_platform"]] = None
        frame = pd.concat([frame, separate], ignore_index=True)
        frame["payment_date"] = frame["event_date"]
    if keys:
        result = frame.groupby(keys, dropna=False, observed=True).agg(**aggregations).reset_index()
    else:
        result = pd.DataFrame([{name: frame[column].agg(op) for name, (column, op) in aggregations.items()}])
    denominator = result["transaction_count"]
    result["cancel_rate"] = result.pop("cohort_cancel").div(denominator.where(denominator.ne(0)))
    result["net_sales"] = result["payment_amount_sum"] - result["cancel_amount_sum"]
    return result


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 그룹별 현재·비교 기간 지표와 증감을 계산하고 조건과 순위를 적용한다.
def dynamic(scope, arguments):
    selected = arguments["filters"].model_dump(mode="json", exclude_none=True)
    period = Period.model_validate(selected)
    keys = list(arguments["group_by"])
    if "merchant_id" in keys and "platform_id" not in keys:
        keys.insert(keys.index("merchant_id"), "platform_id")
    metrics = arguments["metrics"]
    detail = {
        name: value for name, value in selected.items()
        if name not in {*ENTITIES, "start_date", "end_date"}
    }

    def load(window):
        frame, failure = facts(scope, window, include_cancellations=True)
        if failure or frame.empty:
            return None, failure
        return grouped(frame, keys, window, detail), None

    current, failure = load(period)
    if failure:
        return models.unavailable(failure)
    if current is None:
        return {"status": "NO_DATA"}
    output = current[keys + metrics].copy()
    notes = []
    if any(metric in metrics for metric in ("cancel_count", "cancel_amount_sum", "net_sales")):
        notes.append("취소액과 취소건수는 취소 발생일 기준이며, 순매출은 기간 승인액에서 기간 취소액을 뺀 값입니다.")
    if "cancel_rate" in metrics:
        notes.append("취소율은 해당 기간 승인 건 중 기간 종료일까지 취소된 건의 비율입니다.")
    previous_period = None
    comparison = arguments.get("comparison")
    if comparison:
        if comparison == "previous":
            days = (period.end_date - period.start_date).days + 1
            previous_period = period.model_copy(update={
                "start_date": period.start_date - timedelta(days=days),
                "end_date": period.start_date - timedelta(days=1),
            })
        else:
            previous_period = period.model_copy(update=comparison.model_dump())
        previous, failure = load(previous_period)
        if failure:
            return models.unavailable(failure)
        join_keys = keys.copy()
        if "payment_date" in keys:
            join_keys = ["day_offset" if key == "payment_date" else key for key in keys]
            output["day_offset"] = (output["payment_date"] - pd.Timestamp(period.start_date)).dt.days
            if previous is not None:
                previous["day_offset"] = (previous["payment_date"] - pd.Timestamp(previous_period.start_date)).dt.days
        prior_columns = {metric: metric + "_previous" for metric in metrics}
        if previous is None:
            output = output.assign(**dict.fromkeys(prior_columns.values(), float("nan")))
        else:
            previous = previous[join_keys + metrics].rename(columns=prior_columns)
            output = output.merge(previous, on=join_keys, how="left") if join_keys else output.join(previous)
        output = output.drop(columns="day_offset", errors="ignore")
        for metric in metrics:
            baseline = output[prior_columns[metric]]
            difference = output[metric] - baseline
            output[metric + "_difference"] = difference
            output[metric + "_change_ratio"] = difference.div(baseline.where(baseline.gt(0)))
        notes.append("비교 기간 지표가 없으면 차이와 증감률을 비우며, 비교값이 0 이하이면 증감률을 비웁니다.")
        if "payment_date" in keys:
            notes.append("일자별 비교는 각 기간 시작일부터 같은 순번의 날짜를 짝지어 계산합니다.")

    operators = {"gt": gt, "gte": ge, "lt": lt, "lte": le, "eq": eq}
    for condition in arguments["having"]:
        matches = operators[condition.operator](output[condition.metric], condition.value)
        output = output.loc[matches.fillna(False)]
    sort_by = arguments.get("sort_by")
    if sort_by:
        output = output.sort_values(sort_by, ascending=not arguments["descending"], kind="stable")
    limit = arguments["limit"]
    if output.empty:
        return {"status": "NO_DATA", "reason": "NO_MATCHING_GROUPS"}
    return {
        "status": "READY", "data": output.head(limit), "truncated": len(output) > limit,
        "group_by": keys, "metrics": metrics, "sort_by": sort_by, "notes": notes,
        "metadata": {"start_date": period.start_date, "end_date": period.end_date,
                     "previous_start_date": previous_period.start_date if previous_period else None,
                     "previous_end_date": previous_period.end_date if previous_period else None},
    }


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 승인·취소 통계와 직전 동일 기간의 실측 결과를 계산한다.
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


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 검증된 도구 호출을 기존 통계·모델 함수에 연결한다.
def execute(name, scope, as_of, question, *, forecast_through=None, **arguments):
    if name == "dynamic_analysis":
        return dynamic(scope, arguments)
    if name == "forecast_transactions":
        origin = date.fromisoformat(str(arguments.get("origin_date") or forecast_through or as_of))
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


def registry(scope, as_of, question, *, forecast_through=None):
    return {
        name: StructuredTool.from_function(
            func=partial(execute, name, scope, as_of, question, forecast_through=forecast_through), name=name,
            description=name, args_schema=schema,
        )
        for name, schema in SCHEMAS.items()
    }
