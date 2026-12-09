# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 관측이 확인된 정보계 데이터로 기존 모델을 실행하고 리포트 결과를 구성한다.
# 담당자: 최윤하 | 날짜: 2026-12-10 | 기능: 통계 리포트에 카드 이용 특성과 업종별 카드사 분포를 추가한다.
# 담당자: 최윤하 | 날짜: 2026-12-10 | 기능: 간편결제, 시간대, 거래 사후 결과 및 플랫폼 집중도를 통계 리포트에 제공한다.
"""Information-system adapters for saved report models."""

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import lru_cache
import logging
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator

import pandas as pd

from analytics import merchant_clustering as merchants
from analytics import payment_clustering as payments
from analytics import transaction_anomaly as anomalies
from analytics import transaction_forecast as forecast
from analytics.api.reports import (
    PayoutBreakdown, Period, Point, Response, Scope, Summary, filters, get_settlements,
    get_summary, get_trends, latest_observation, report_cursor, select,
)
from analytics.report_weather import weather_inputs
from analytics.transaction_preprocessing import COMMON_COLUMNS, standardize_transactions
from analytics.transaction_statistics import (
    CARD_DIMENSIONS, calculate_card_statistics, calculate_woori_card_statistics,
    calculate_cancellation_statistics, calculate_service_statistics, calculate_easy_pay_statistics,
    calculate_easy_pay_trend, calculate_payment_pattern, calculate_platform_concentration,
)

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"
MAX_PAYMENTS = 100_000
MERCHANT_KEYS = merchants.GROUP_COLUMNS
PLATFORM_KEYS = anomalies.GROUP_COLUMNS
LOG = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def load_bundle(model, filename, loader):
    return loader(ARTIFACTS / model / "global" / filename)


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 관측이 확인된 날짜를 실제 공백 기준으로 나누어 모든 연속 구간을 반환한다.
def coverage(observed, columns):
    days = observed[columns + ["payment_date"]].drop_duplicates().sort_values(columns + ["payment_date"])
    days["run"] = days.groupby(columns)["payment_date"].diff().ne(pd.Timedelta(days=1)).groupby(
        [days[column] for column in columns]
    ).cumsum()
    return (
        days.groupby(columns + ["run"])["payment_date"]
        .agg(start_date="min", end_date="max")
        .reset_index().drop(columns="run")
    )


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 입점사 관측 행을 원장 건수와 대조하고 상위 계열의 완전한 관측일을 계산한다.
def observed_payments(daily_rows, frame, start, end):
    key = MERCHANT_KEYS + ["payment_date"]
    daily = pd.DataFrame(daily_rows, columns=key + forecast.TARGET_COLUMNS).dropna(subset=key)
    daily["payment_date"] = pd.to_datetime(daily["payment_date"])
    for column in forecast.TARGET_COLUMNS:
        daily[column] = pd.to_numeric(daily[column], errors="raise")
    known_days = daily[key]
    if frame is not None:
        facts = frame.loc[frame["payment_date"].between(start, end)].dropna(subset=MERCHANT_KEYS)
        counts = facts.groupby(key).size().rename("source_count")
        known_days = pd.concat([known_days, facts[key]], ignore_index=True)
        daily = daily.join(counts, on=key)
        daily = daily.loc[daily["transaction_count"].eq(daily["source_count"].fillna(0))]
    daily = daily.loc[daily["transaction_count"].ge(0) & daily["gross_sales"].ge(0)]
    daily = daily.loc[daily["transaction_count"].ne(0) | daily["gross_sales"].eq(0)]

    # 활성 종료 메타데이터가 없으므로 확인된 첫날 이후의 빈 관측일은 결측으로 유지한다.
    starts = known_days.groupby(MERCHANT_KEYS, as_index=False)["payment_date"].min()
    dates = pd.date_range(start, end)
    levels = {"platform": PLATFORM_KEYS, "industry": ["industry"], "total": []}
    complete = {}
    for level, columns in levels.items():
        expected = starts.groupby(columns + ["payment_date"]).size().rename("expected")
        actual = daily.groupby(columns + ["payment_date"]).size().rename("actual")
        groups = starts[columns].drop_duplicates() if columns else pd.DataFrame(index=[0])
        grid = groups.merge(pd.DataFrame({"payment_date": dates}), how="cross")
        grid = grid.join(expected, on=columns + ["payment_date"]).join(actual, on=columns + ["payment_date"])
        new = grid["expected"].fillna(0)
        active = new.groupby([grid[c] for c in columns]).cumsum() if columns else new.cumsum()
        complete[level] = grid.loc[active.gt(0) & active.eq(grid["actual"]), columns + ["payment_date"]]
    return daily, complete


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 전체·업종·플랫폼별 연속 관측 이력으로 최대 30일의 결제금액과 건수를 추론한다.
def forecast_rows(daily, complete, end, horizon=30):
    start = pd.Timestamp(end - timedelta(days=27))
    platform_daily = (
        daily.loc[daily["payment_date"].ge(start)]
        .groupby(PLATFORM_KEYS + ["payment_date"], as_index=False)[forecast.TARGET_COLUMNS].sum()
        .rename(columns={"payment_date": "date"})
    )
    panel = forecast.build_daily_panel(None, start, end, observed_daily=platform_daily)
    valid = []
    for level, days in complete.items():
        keys = [c for c in days.columns if c != "payment_date"] + ["date"]
        valid.append(panel.loc[panel["level"].eq(level)].merge(
            days.rename(columns={"payment_date": "date"}), on=keys,
        ))
    panel = pd.concat(valid, ignore_index=True).sort_values(["series_id", "date"])
    # 기존 모델은 마지막 관측일까지 이어진 7~28일만 사용한다.
    panel["run"] = panel.groupby("series_id")["date"].diff().ne(pd.Timedelta(days=1)).groupby(
        panel["series_id"]
    ).cumsum()
    series = panel.groupby(["series_id", "run"])["date"]
    panel = panel.loc[series.transform("max").eq(pd.Timestamp(end)) & series.transform("size").ge(7)]
    if panel.empty:
        return None

    origin = pd.Timestamp(end + timedelta(days=1))
    observed, future = weather_inputs(origin)
    calendar_end = end + timedelta(days=horizon)
    result = forecast.forecast_payments(
        load_bundle("forecast", "forecast_models.joblib", forecast.load_forecast_bundle),
        panel, observed, future, origin, horizon, calendar(start.date(), calendar_end), calendar_end,
    )
    return [
        {"date": row.target_date.date().isoformat(), "gross_sales": str(round(row.predicted_gross_sales)),
         "transaction_count": round(row.predicted_transaction_count), "series_id": row.series_id,
         "level": row.level, "industry": row.industry, "platform_id": row.platform_id, "lead_day": int(row.lead_day),
         "weather_forecast_used": bool(row.forecast_available),
         "weather_observation_used": result.attrs["weather_observation_available"]}
        for row in result.itertuples(index=False)
    ]


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 경보 유형에 맞는 거래로 입점사별 기준 대비 변동을 설명한다.
def alert_contributors(frame, alert):
    source = frame
    if alert["family"] == "cancel":
        lag = frame["canceled_at"] - frame["payment_at"]
        canceled = lag.ge(pd.Timedelta(0)) & lag.lt(pd.Timedelta(days=anomalies.CANCEL_OBSERVATION_DAYS))
        source = frame.loc[canceled & frame["canceled_at"].lt(alert["available_at"])].assign(
            payment_amount=lambda rows: rows["cancel_amount"],
        )
    result = anomalies.analyze_merchant_contribution(source, alert)
    changed = result.loc[result["sales_delta"].ne(0) | result["count_delta"].ne(0)]
    return [
        {"merchant_id": row.merchant_id, "amount_delta": str(round(row.sales_delta)),
         "count_delta": float(row.count_delta), "share": float(row.contribution_share)}
        for row in changed.head(5).itertuples(index=False)
    ]


# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 연속 관측 구간에서 요청된 결제 패턴 또는 취소율 경보 결과를 집계한다.
def anomaly_rows(frame, observed, start, end, cutoff, family="both"):
    intervals = coverage(observed, PLATFORM_KEYS)
    if intervals.empty:
        return None
    bundle = load_bundle("anomaly", "anomaly_models.joblib", anomalies.load_anomaly_models)
    holidays = calendar(intervals["start_date"].min().date(), end)
    windows = []
    # 기존 패널은 호출 한 번에 플랫폼당 구간 한 개를 받는다.
    for _, batch in intervals.groupby(intervals.groupby(PLATFORM_KEYS).cumcount()):
        result = anomalies.detect_platform_anomalies(frame, batch, holidays, cutoff, bundle)
        windows.extend(rows for key, rows in result.items() if not rows.empty and family in ("both", key))
    if not windows:
        return None
    scored = pd.concat(windows, ignore_index=True)
    scored = scored.loc[scored["date"].between(pd.Timestamp(start), pd.Timestamp(end))]
    if scored.empty:
        return None
    detected = scored.loc[scored["is_detected"]].sort_values("date", ascending=False)
    return {
        "scored_windows": len(scored),
        "alert_count": len(detected),
        "alerts": [
            {"date": row["date"].date().isoformat(), "industry": row["industry"],
             "platform_id": row["platform_id"], "family": row["family"], "score": float(row["anomaly_score"]),
             "contributors": alert_contributors(frame, row)}
            for row in detected.head(100).to_dict("records")
        ],
    }


def calendar(start, end):
    import holidays

    years = range(start.year, end.year + 1)
    kr = holidays.country_holidays("KR", years=years)
    return pd.DatetimeIndex(sorted(kr))


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 모델별로 결과, 입력 부족, 모델 파일 또는 실행 오류 상태를 반환한다.
def run_model(predict, *args):
    try:
        data = predict(*args)
    except FileNotFoundError:
        return {"status": "UNAVAILABLE", "reason": "MODEL_FILE_MISSING"}
    except Exception as error:
        LOG.warning("Report model %s failed (%s)", predict.__name__, type(error).__name__)
        return {"status": "UNAVAILABLE", "reason": "INFERENCE_FAILED"}
    return {"status": "READY", "data": data} if data else {"status": "NO_DATA"}


def amount(value):
    return str(round(value)) if pd.notna(value) else None


def metric(value):
    return float(value) if pd.notna(value) else None


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 기준일까지 끝난 관측 구간에서 입점사를 분류하고 군집 특성과 소속을 반환한다.
def merchant_rows(frame, observed, cutoff):
    intervals = coverage(observed, MERCHANT_KEYS)
    intervals = intervals.loc[intervals["end_date"].eq(cutoff - pd.Timedelta(days=1))]
    if intervals.empty:
        return None
    result = merchants.analyze_merchant_clusters(
        frame, intervals, cutoff,
        load_bundle("merchant_clustering", "merchant_clustering.joblib", merchants.load_merchant_model),
    )
    return [
        {"cluster": int(cluster), "name": str(name), "count": len(group),
         "daily_sales": amount(group["daily_sales"].mean()),
         "avg_payment_amount": amount(group["avg_payment_amount"].mean()),
         "daily_count": metric(group["daily_count"].mean()),
         "active_day_ratio": metric(group["active_day_ratio"].mean()),
         "cancel_rate_14d": metric(group["cancel_rate_14d"].mean()),
         "easy_pay_share": metric(group["easy_pay_share"].mean()),
         "merchants": [
             {"merchant_id": row.merchant_id, "platform_id": row.platform_id, "industry": row.industry,
              "history_days": int(row.history_days), "transaction_count": int(row.transaction_count)}
             for row in group.sort_values(MERCHANT_KEYS).itertuples(index=False)
         ]}
        for (cluster, name), group in result.groupby(["cluster", "cluster_name"])
    ]


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 결제 군집의 금액·시간대·수단 특성을 개별 결제 식별자 없이 반환한다.
def payment_rows(frame):
    eligible = frame.loc[frame["payment_amount"].gt(0) & frame["payment_at"].notna()]
    if eligible.empty:
        return None
    result = payments.analyze_payment_clusters(
        eligible, load_bundle("payment_clustering", "payment_clustering.joblib", payments.load_payment_model),
    )
    # 인사이트 함수는 상대금액 프로필을 통해 summarize_payment_clusters()를 재사용한다.
    insights = payments.summarize_payment_insights(result)
    profiles = insights["cluster_profiles"]
    hours = insights["hourly_counts"]
    names = result.groupby("cluster")["cluster_name"].first()
    return [
        {"cluster": int(cluster), "name": str(names[cluster]), "count": int(profile.transaction_count),
         "share": float(profile.transaction_share), "avg_payment_amount": amount(profile.avg_payment_amount),
         "median_payment_amount": amount(profile.median_payment_amount),
         "easy_pay_share": metric(profile.easy_pay_share), "weekend_share": metric(profile.weekend_share),
         "evening_share": metric(profile.evening_share), "credit_card_share": metric(profile.credit_card_share),
         "peak_hour": int(hours.loc[cluster].idxmax())}
        for cluster, profile in profiles.iterrows()
    ]


# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 결제 표본에서 연관규칙을 계산하고 필요한 경우 규칙이 없는 표본을 구분한다.
def association_rows(frame, include_empty=False):
    eligible = frame.loc[frame["payment_amount"].gt(0) & frame["payment_at"].notna()]
    rules = payments.discover_payment_rules(eligible)
    if rules.empty and (eligible.empty or not include_empty):
        return None
    columns = ["antecedent", "consequent", "support", "confidence", "lift", "comparison_scope"]
    return {
        "sample_count": min(len(eligible), 50_000),
        "rule_count": len(rules),
        "rules": rules.loc[:, columns].head(30).to_dict("records") if not rules.empty else [],
    }


# The request carries filters only. Scope is supplied independently by the authenticated caller.
class ForecastPeriod(Period):
    horizon: Annotated[
        Literal[7, 30], BeforeValidator(lambda value: int(value) if value in ("7", "30") else value)
    ] = 7


class AnalysisMetadata(BaseModel):
    start_date: date
    end_date: date
    filters: dict[str, str]
    through: date | None = None
    latest_observed_date: date | None = None
    latest_observation_loaded_at: datetime | None = None
    horizon: Literal[7, 30] | None = None
    target_start_date: date | None = None
    target_end_date: date | None = None
    timezone: Literal["Asia/Seoul"] = "Asia/Seoul"


class AnalysisResult[T](BaseModel):
    status: Literal["READY", "NO_DATA", "UNAVAILABLE"]
    data: T | None = None
    reason: Literal["MODEL_FILE_MISSING", "INFERENCE_FAILED", "ROW_LIMIT", "INVALID_TRANSACTION_DATA"] | None = None
    metadata: AnalysisMetadata


class CardDimensionRow(BaseModel):
    value: str
    payment_amount: str
    transaction_count: int
    amount_share: float | None
    count_share: float | None
    avg_payment_amount: float | None


class WooriCardRow(BaseModel):
    industry: str | None
    total_card_amount: str
    total_card_count: int
    woori_amount: str
    woori_count: int
    woori_amount_share: float
    woori_count_share: float


class IndustryCardIssuers(BaseModel):
    industry: str | None
    issuers: list[CardDimensionRow]


class CardStatistics(BaseModel):
    dimensions: dict[str, list[CardDimensionRow]]
    issuers_by_industry: list[IndustryCardIssuers]
    woori_by_industry: list[WooriCardRow]


class EasyPayPoint(BaseModel):
    date: date
    easy_pay_amount: str
    easy_pay_count: int
    easy_pay_amount_share: float | None
    easy_pay_count_share: float | None


class PaymentPatternRow(BaseModel):
    value: str
    gross_sales: str
    transaction_count: int
    daily_avg_sales: float | None
    daily_avg_count: float | None


class CancellationStatistics(BaseModel):
    observation_days: int
    eligible_count: int
    excluded_count: int
    canceled_count: int
    cancel_count_rate: float | None
    cancel_amount_rate: float | None
    cancel_elapsed_days: float | None


class ServiceStatistics(BaseModel):
    valid_count: int
    completed_count: int
    unconfirmed_count: int
    completion_rate: float | None
    completion_elapsed_days: float | None


class PlatformConcentration(BaseModel):
    platform_count: int
    top1_share: float | None
    top3_share: float | None
    top5_share: float | None


class PaymentDetails(BaseModel):
    easy_pay_dimensions: dict[str, list[CardDimensionRow]]
    easy_pay_trend: list[EasyPayPoint]
    payment_patterns: dict[str, list[PaymentPatternRow]]
    cancellation: CancellationStatistics | None
    service: ServiceStatistics | None
    outcome_through: date | None
    platform_concentration: PlatformConcentration


class StatisticsData(BaseModel):
    summary: Response[Summary]
    trends: list[Point]
    settlements: PayoutBreakdown
    card_statistics: AnalysisResult[CardStatistics]
    payment_details: AnalysisResult[PaymentDetails]


class ForecastPoint(BaseModel):
    date: date
    gross_sales: str
    transaction_count: int
    series_id: str
    level: Literal["total", "industry", "platform"]
    industry: str
    platform_id: str
    lead_day: int
    weather_forecast_used: bool
    weather_observation_used: bool


class Contributor(BaseModel):
    merchant_id: str
    amount_delta: str
    count_delta: float
    share: float


class Alert(BaseModel):
    date: date
    industry: str
    platform_id: str
    family: Literal["payment", "cancel"]
    score: float
    contributors: list[Contributor]


class AnomalyData(BaseModel):
    scored_windows: int
    alert_count: int
    alerts: list[Alert]


class MerchantAssignment(BaseModel):
    merchant_id: str
    platform_id: str
    industry: str
    history_days: int
    transaction_count: int


class MerchantCluster(BaseModel):
    cluster: int
    name: str
    count: int
    daily_sales: str | None
    avg_payment_amount: str | None
    daily_count: float | None
    active_day_ratio: float | None
    cancel_rate_14d: float | None
    easy_pay_share: float | None
    merchants: list[MerchantAssignment]


class PaymentCluster(BaseModel):
    cluster: int
    name: str
    count: int
    share: float
    avg_payment_amount: str | None
    median_payment_amount: str | None
    easy_pay_share: float | None
    weekend_share: float | None
    evening_share: float | None
    credit_card_share: float | None
    peak_hour: int


class AssociationRule(BaseModel):
    antecedent: str
    consequent: str
    support: float
    confidence: float
    lift: float
    comparison_scope: str


class AssociationData(BaseModel):
    sample_count: int
    rule_count: int
    rules: list[AssociationRule]


@dataclass
class ObservedInputs:
    metadata: AnalysisMetadata
    frame: pd.DataFrame | None = None
    daily: pd.DataFrame | None = None
    complete: dict[str, pd.DataFrame] | None = None
    anomaly_through: date | None = None
    failure: str | None = None


def analysis_metadata(period, where):
    return AnalysisMetadata(start_date=period.start_date, end_date=period.end_date, filters=where)


# 담당자: 최윤하 | 날짜: 2026-12-10 | 기능: 검증된 조건과 카드 결제 제한을 적용해 분석에 필요한 결제를 조회한다.
def read_payments(cursor, where, start, end, *, cards_only=False):
    columns = ", ".join(
        "CAST(payment_record_id AS CHAR) AS transaction_key" if name == "transaction_key" else name
        for name in COMMON_COLUMNS
    )
    condition = "payment_date BETWEEN %s AND %s"
    if cards_only:
        condition += " AND card_amount_krw > 0"
    return select(
        cursor, "analytics_payment", columns, where, condition,
        (start, end), f"LIMIT {MAX_PAYMENTS + 1}",
    )


def standardize_report_rows(rows):
    if len(rows) > MAX_PAYMENTS:
        return None, "ROW_LIMIT"
    try:
        return standardize_transactions(pd.DataFrame(rows, columns=COMMON_COLUMNS), source_timezone="UTC"), None
    except (TypeError, ValueError, OverflowError, KeyError) as error:
        LOG.warning("Report input preprocessing failed (%s)", type(error).__name__)
        return None, "INVALID_TRANSACTION_DATA"


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 인가 범위에서 관측 근거와 결제를 대조해 기존 분석 기준일과 구간을 정한다.
def prepare_observed(period, scope, *, include_selected=False):
    where = filters(scope, period)
    today = pd.Timestamp.now(tz="Asia/Seoul").date()
    start = period.start_date
    prepared = ObservedInputs(analysis_metadata(period, where))
    with report_cursor() as cursor:
        observation = latest_observation(cursor, where)
        prepared.metadata = prepared.metadata.model_copy(update=observation)
        latest = prepared.metadata.latest_observed_date
        if latest is None or latest < start or start >= today:
            return prepared
        end_limit = min(period.end_date, latest)
        history_start = start - timedelta(days=55)
        daily_rows = select(
            cursor, "analytics_merchant_daily",
            "industry, platform_id, merchant_id, stat_date AS payment_date, gross_sales, transaction_count",
            where, "stat_date BETWEEN %s AND %s", (history_start, end_limit),
        )
        if not any(row["payment_date"] >= start for row in daily_rows):
            return prepared
        raw_end = min(period.end_date, today) if include_selected else end_limit
        rows = read_payments(cursor, where, history_start, raw_end)

    prepared.frame, prepared.failure = standardize_report_rows(rows)
    if prepared.failure == "INVALID_TRANSACTION_DATA":
        return prepared
    daily, complete = observed_payments(daily_rows, prepared.frame, pd.Timestamp(history_start), pd.Timestamp(end_limit))
    observed_end = daily["payment_date"].max()
    if pd.isna(observed_end) or observed_end.date() < start:
        return prepared
    complete_end = complete["total"].loc[
        complete["total"]["payment_date"].ge(pd.Timestamp(start)), "payment_date"
    ].max()
    prepared.metadata.through = (complete_end if pd.notna(complete_end) else observed_end).date()
    prepared.anomaly_through = observed_end.date()
    prepared.daily = daily
    prepared.complete = complete
    return prepared


# 담당자: 최윤하 | 날짜: 2026-12-10 | 기능: 선택 기간의 전체 결제 또는 카드 결제를 일별 관측 테이블과 독립적으로 준비한다.
def prepare_selected(period, scope, *, cards_only=False):
    where = filters(scope, period)
    metadata = analysis_metadata(period, where)
    today = pd.Timestamp.now(tz="Asia/Seoul").date()
    end = min(period.end_date, today)
    if period.start_date > end:
        return metadata, None, None
    with report_cursor() as cursor:
        rows = read_payments(cursor, where, period.start_date, end, cards_only=cards_only)
    frame, failure = standardize_report_rows(rows)
    if frame is not None and not frame.empty:
        metadata.through = frame["payment_date"].max().date()
    return metadata, frame, failure


def unavailable(failure):
    return {"status": "UNAVAILABLE", "reason": failure}


def observed_forecast(prepared, horizon):
    if prepared.daily is None:
        return unavailable(prepared.failure) if prepared.failure else {"status": "NO_DATA"}
    end = prepared.metadata.through
    daily = prepared.daily.loc[prepared.daily["payment_date"].le(pd.Timestamp(end))]
    return run_model(forecast_rows, daily, prepared.complete, end, horizon)


# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 지정된 이상징후 유형을 관측 구간에서 평가한다.
def observed_anomalies(prepared, start, family="both"):
    if prepared.failure:
        return unavailable(prepared.failure)
    if prepared.daily is None:
        return {"status": "NO_DATA"}
    end = prepared.anomaly_through
    cutoff = pd.Timestamp(end + timedelta(days=1))
    historical = prepared.frame.loc[prepared.frame["payment_date"].lt(cutoff)]
    return run_model(anomaly_rows, historical, prepared.complete["platform"], start, end, cutoff, family)


def observed_merchants(prepared):
    if prepared.failure:
        return unavailable(prepared.failure)
    if prepared.daily is None:
        return {"status": "NO_DATA"}
    cutoff = pd.Timestamp(prepared.metadata.through + timedelta(days=1))
    historical = prepared.frame.loc[prepared.frame["payment_date"].lt(cutoff)]
    daily = prepared.daily.loc[prepared.daily["payment_date"].lt(cutoff)]
    return run_model(merchant_rows, historical, daily, cutoff)


def payment_dimension_rows(rows, dimension):
    return [
        CardDimensionRow(
            value=row[dimension],
            payment_amount=str(row["payment_amount"]),
            transaction_count=row["transaction_count"],
            amount_share=metric(row["amount_share"]),
            count_share=metric(row["count_share"]),
            avg_payment_amount=metric(row["avg_payment_amount"]),
        )
        for row in rows.to_dict("records")
    ]


def card_dimension_rows(frame, period, dimension):
    rows = calculate_card_statistics(frame, period.start_date, period.end_date, dimension)
    return payment_dimension_rows(rows, dimension)


# 담당자: 최윤하 | 날짜: 2026-12-10 | 기능: 권한 범위 안의 선택 기간 결제에서 카드 상세 분포와 업종별 카드사 비중을 집계한다.
def get_card_statistics(period: Period, scope: Scope) -> AnalysisResult[CardStatistics]:
    metadata, frame, failure = prepare_selected(period, scope, cards_only=True)
    if failure:
        return AnalysisResult[CardStatistics](metadata=metadata, **unavailable(failure))
    if frame is None or not frame["card_amount_krw"].gt(0).any():
        return AnalysisResult[CardStatistics](status="NO_DATA", metadata=metadata)

    dimensions = {
        dimension: card_dimension_rows(frame, period, dimension)
        for dimension in sorted(CARD_DIMENSIONS)
    }
    issuers_by_industry = [
        IndustryCardIssuers(
            industry=industry if pd.notna(industry) else None,
            issuers=card_dimension_rows(group, period, "card_issuer"),
        )
        for industry, group in frame.groupby("industry", dropna=False)
    ]
    rows = calculate_woori_card_statistics(frame, period.start_date, period.end_date)
    woori_by_industry = [
        WooriCardRow.model_validate({
            **row,
            "industry": row["industry"] if pd.notna(row["industry"]) else None,
            "total_card_amount": str(row["total_card_amount"]),
            "woori_amount": str(row["woori_amount"]),
        })
        for row in rows.to_dict("records")
    ]
    return AnalysisResult[CardStatistics](
        status="READY", metadata=metadata,
        data=CardStatistics(
            dimensions=dimensions, issuers_by_industry=issuers_by_industry,
            woori_by_industry=woori_by_industry,
        ),
    )


# 담당자: 최윤하 | 날짜: 2026-12-10 | 기능: 선택 기간 결제에서 간편결제, 시간 패턴, 취소·완료 현황과 매출 집중도를 집계한다.
def payment_detail_rows(frame, start, end, cutoff):
    easy_pay_dimensions = {
        dimension: payment_dimension_rows(
            calculate_easy_pay_statistics(frame, start, end, dimension), dimension,
        )
        for dimension in ("easy_pay_provider", "easy_pay_funding_type")
    }
    easy_pay_trend = [
        EasyPayPoint(
            date=row["period_date"].date(),
            easy_pay_amount=str(row["easy_pay_amount"]),
            easy_pay_count=row["easy_pay_count"],
            easy_pay_amount_share=metric(row["easy_pay_amount_share"]),
            easy_pay_count_share=metric(row["easy_pay_count_share"]),
        )
        for row in calculate_easy_pay_trend(frame, start, end).to_dict("records")
    ]
    payment_patterns = {}
    holiday_dates = calendar(start, end)
    for dimension in ("hour", "day_type"):
        rows = calculate_payment_pattern(frame, start, end, dimension, holiday_dates=holiday_dates)
        payment_patterns[dimension] = [
            PaymentPatternRow(
                value=str(row[dimension]),
                gross_sales=str(row["gross_sales"]),
                transaction_count=row["transaction_count"],
                daily_avg_sales=metric(row["daily_avg_sales"]),
                daily_avg_count=metric(row["daily_avg_count"]),
            )
            for row in rows.to_dict("records")
        ]

    outcome_through = min(end, cutoff.date() - timedelta(days=1))
    cancellation = service = None
    if start <= outcome_through:
        canceled = calculate_cancellation_statistics(frame, start, outcome_through, cutoff).iloc[0]
        completed = calculate_service_statistics(frame, start, outcome_through, cutoff).iloc[0]
        cancellation = CancellationStatistics.model_validate({
            field: metric(canceled[field]) for field in CancellationStatistics.model_fields
        })
        service = ServiceStatistics.model_validate({
            field: metric(completed[field]) for field in ServiceStatistics.model_fields
        })

    platforms = (
        frame.dropna(subset=["platform_id"]).groupby("platform_id", as_index=False)["payment_amount"]
        .sum().rename(columns={"payment_amount": "gross_sales"})
    )
    concentration = calculate_platform_concentration(platforms)
    return PaymentDetails(
        easy_pay_dimensions=easy_pay_dimensions, easy_pay_trend=easy_pay_trend,
        payment_patterns=payment_patterns, cancellation=cancellation, service=service,
        outcome_through=outcome_through if cancellation is not None else None,
        platform_concentration=PlatformConcentration(
            platform_count=len(platforms), **{key: metric(value) for key, value in concentration.items()},
        ),
    )


# 담당자: 최윤하 | 날짜: 2026-12-10 | 기능: 인가된 조회 범위의 추가 결제 통계를 기본 통계와 독립적으로 반환한다.
def get_payment_details(period: Period, scope: Scope) -> AnalysisResult[PaymentDetails]:
    metadata, frame, failure = prepare_selected(period, scope)
    if failure:
        return AnalysisResult[PaymentDetails](metadata=metadata, **unavailable(failure))
    if frame is None or frame.empty:
        return AnalysisResult[PaymentDetails](status="NO_DATA", metadata=metadata)
    cutoff = pd.Timestamp.now(tz="Asia/Seoul").normalize().tz_localize(None)
    end = min(period.end_date, cutoff.date())
    return AnalysisResult[PaymentDetails](
        metadata=metadata, **run_model(payment_detail_rows, frame, period.start_date, end, cutoff),
    )


# 담당자: 최윤하 | 날짜: 2026-12-10 | 기능: 인가된 조회 범위의 기본 통계와 결제 상세 통계를 하나의 리포트로 반환한다.
def get_statistics_report(period: Period, scope: Scope) -> AnalysisResult[StatisticsData]:
    where = filters(scope, period)
    summary = get_summary(period, scope)
    data = StatisticsData(
        summary=summary, trends=get_trends(period, scope).data, settlements=get_settlements(period, scope).data,
        card_statistics=get_card_statistics(period, scope),
        payment_details=get_payment_details(period, scope),
    )
    return AnalysisResult[StatisticsData](
        status=summary.status, data=data, metadata=analysis_metadata(period, where),
    )


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 검증된 기간과 범위에서 선택한 예측 일수만 추론한다.
def get_forecast_report(period: ForecastPeriod, scope: Scope) -> AnalysisResult[list[ForecastPoint]]:
    prepared = prepare_observed(period, scope)
    result = observed_forecast(prepared, period.horizon)
    metadata = prepared.metadata
    metadata.horizon = period.horizon
    if result["status"] == "READY":
        metadata.target_start_date = metadata.through + timedelta(days=1)
        metadata.target_end_date = metadata.through + timedelta(days=period.horizon)
    return AnalysisResult[list[ForecastPoint]](**result, metadata=metadata)


# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 인가된 관측 구간에서 선택된 이상징후 유형을 독립 실행한다.
def get_anomaly_report(period: Period, scope: Scope, *, family="both") -> AnalysisResult[AnomalyData]:
    prepared = prepare_observed(period, scope)
    result = observed_anomalies(prepared, period.start_date, family)
    metadata = prepared.metadata.model_copy(update={"through": prepared.anomaly_through})
    return AnalysisResult[AnomalyData](**result, metadata=metadata)


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 인가된 거래와 관측 구간으로 입점사 군집만 추론한다.
def get_merchant_report(period: Period, scope: Scope) -> AnalysisResult[list[MerchantCluster]]:
    prepared = prepare_observed(period, scope)
    return AnalysisResult[list[MerchantCluster]](**observed_merchants(prepared), metadata=prepared.metadata)


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 인가된 선택 기간의 결제에서 결제 패턴 군집만 추론한다.
def get_payment_report(period: Period, scope: Scope) -> AnalysisResult[list[PaymentCluster]]:
    metadata, frame, failure = prepare_selected(period, scope)
    result = unavailable(failure) if failure else run_model(payment_rows, frame) if frame is not None else {"status": "NO_DATA"}
    return AnalysisResult[list[PaymentCluster]](**result, metadata=metadata)


# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 인가된 결제 표본의 연관규칙 결과와 표본 상태를 반환한다.
def get_association_report(period: Period, scope: Scope, *, include_empty=False) -> AnalysisResult[AssociationData]:
    metadata, frame, failure = prepare_selected(period, scope)
    result = unavailable(failure) if failure else run_model(association_rows, frame, include_empty) if frame is not None else {"status": "NO_DATA"}
    return AnalysisResult[AssociationData](**result, metadata=metadata)


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 기존 통합 호출의 기준일·응답 호환성을 유지한다.
def get_model_report(period: Period, scope: Scope):
    prepared = prepare_observed(period, scope, include_selected=True)
    end = prepared.metadata.through
    observation = prepared.metadata.model_dump(include={"latest_observed_date", "latest_observation_loaded_at"})
    no_data = {"status": "NO_DATA"}
    names = ("forecast", "forecast_series", "anomalies", "merchant_clustering", "payment_clustering", "association_rules")
    if end is None:
        state = unavailable(prepared.failure) if prepared.failure == "INVALID_TRANSACTION_DATA" else no_data
        return {"through": None, **observation, **dict.fromkeys(names, state)}
    series = observed_forecast(prepared, 30)
    legacy = series
    if series["status"] == "READY":
        total = [row for row in series["data"] if row["level"] == "total" and row["lead_day"] <= 7]
        legacy = {"status": "READY", "data": total} if total else no_data
    report = {
        "through": end, "anomaly_through": prepared.anomaly_through, **observation,
        "forecast": legacy, "forecast_series": series,
    }
    if prepared.frame is None:
        return {**report, **dict.fromkeys(names[2:], unavailable("ROW_LIMIT"))}
    selected = prepared.frame.loc[prepared.frame["payment_date"].between(
        pd.Timestamp(period.start_date), pd.Timestamp(period.end_date),
    )]
    return {
        **report,
        "anomalies": observed_anomalies(prepared, period.start_date),
        "merchant_clustering": observed_merchants(prepared),
        "payment_clustering": run_model(payment_rows, selected),
        "association_rules": run_model(association_rows, selected),
    }
