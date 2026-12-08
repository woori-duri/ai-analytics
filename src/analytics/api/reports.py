# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 인가 범위의 결제·지급 리포트와 금융 분석 기본 기간을 제공한다.
"""Read-only reporting routes for the Spring Boot gateway."""

from contextlib import closing, contextmanager
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from hmac import compare_digest
import os
from statistics import median
from typing import Annotated, Literal

from dotenv import load_dotenv
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from pymysql import MySQLError

from analytics.db import connect
from analytics.etl import SEOUL_OFFSET
from analytics.transaction_statistics import calculate_growth_rate


router = APIRouter(prefix="/api/analytics", tags=["analytics"])
internal_key = APIKeyHeader(name="X-Analytics-Key", auto_error=False)
bank_roles = {"BANK_REGISTRAR", "BANK_APPROVER", "BANK_OPERATOR", "SUPER_ADMIN"}
Code = Annotated[str, Field(min_length=1, max_length=64)]
Money = Annotated[str, Field(pattern=r"^-?[0-9]+$")]


class Scope(BaseModel):
    platform_id: Code | None = None
    merchant_id: Code | None = None


class Period(BaseModel):
    start_date: date
    end_date: date
    industry: Annotated[str, Field(min_length=1, max_length=32)] | None = None
    platform_id: Code | None = None
    merchant_id: Code | None = None


class Metadata(BaseModel):
    start_date: date | None = None
    end_date: date | None = None
    timezone: Literal["Asia/Seoul"] = "Asia/Seoul"
    currency: Literal["KRW"] = "KRW"
    unavailable: dict[str, str] = Field(default_factory=dict)


class Response[Data](BaseModel):
    status: Literal["READY", "NO_DATA"]
    data: Data
    metadata: Metadata = Field(default_factory=Metadata)


class Readiness(BaseModel):
    data_available: bool
    forecast: Literal["NOT_READY"] = "NOT_READY"
    anomalies: Literal["NOT_READY"] = "NOT_READY"
    merchant_clustering: Literal["NOT_READY"] = "NOT_READY"
    payment_clustering: Literal["NOT_READY"] = "NOT_READY"
    agent: Literal["NOT_READY"] = "NOT_READY"


class FilterOptions(BaseModel):
    industries: list[str]
    platforms: list[str]
    merchants: list[Scope]
    default_start_date: date | None = None
    default_end_date: date | None = None
    latest_observed_date: date | None = None
    latest_observation_loaded_at: datetime | None = None


class PaymentMethod(BaseModel):
    payment_method: str | None
    transaction_count: int
    gross_sales: Money


class Summary(BaseModel):
    gross_sales: Money
    paid_amount: Money
    transaction_count: int
    cancel_amount: Money
    cancel_count: int
    gross_sales_change_ratio: float | None
    outstanding_amount: Money | None = None
    failed_payout_count: int
    terminal_payout_count: int
    failure_rate: float | None
    average_processing_seconds: float | None
    median_processing_seconds: float | None
    processing_sample_count: int
    last_loaded_at: datetime | None
    payment_methods: list[PaymentMethod]


class Point(BaseModel):
    date: date
    gross_sales: Money
    paid_amount: Money


class IndustryPayout(BaseModel):
    industry: str | None
    paid_amount: Money
    share: float


class PayoutBreakdown(BaseModel):
    paid_amount: Money
    industry_breakdown: list[IndustryPayout]


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 서비스 키를 검증하고 중계 서버가 지정한 은행·플랫폼·입점사 범위를 적용한다.
def access_scope(
    key: Annotated[str | None, Security(internal_key)],
    role: Annotated[str, Header(alias="X-Analytics-Role")],
    platform: Annotated[Code | None, Header(alias="X-Analytics-Platform")] = None,
    merchant: Annotated[Code | None, Header(alias="X-Analytics-Merchant")] = None,
) -> Scope:
    load_dotenv()
    expected = os.getenv("ANALYTICS_INTERNAL_KEY")
    if not expected:
        raise HTTPException(503, detail={"code": "INTERNAL_AUTH_NOT_CONFIGURED"})
    if not key or not compare_digest(key.encode(), expected.encode()):
        raise HTTPException(401, detail={"code": "INVALID_INTERNAL_KEY"})
    if role in bank_roles and platform is None and merchant is None:
        return Scope()
    if role == "PLATFORM" and platform and merchant is None:
        return Scope(platform_id=platform)
    if role == "MERCHANT" and platform and merchant:
        return Scope(platform_id=platform, merchant_id=merchant)
    raise HTTPException(403, detail={"code": "INVALID_SCOPE"})


Access = Annotated[Scope, Depends(access_scope)]
ReportPeriod = Annotated[Period, Query()]


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 조회 조건을 검사하고 호출자의 범위를 SQL 필터에 강제한다.
def filters(scope: Scope, period: Period | None = None):
    values = scope.model_dump(exclude_none=True)
    if period is not None:
        length = (period.end_date - period.start_date).days + 1
        if not 1 <= length <= 366 or period.start_date.year < 1002 or period.end_date.year >= 9999:
            raise HTTPException(422, detail={"code": "INVALID_PERIOD"})
        for column in ("industry", "platform_id", "merchant_id"):
            value = getattr(period, column)
            if value is None:
                continue
            if column in values and values[column] != value:
                raise HTTPException(403, detail={"code": "OUTSIDE_SCOPE"})
            values[column] = value
    if values.get("merchant_id") and not values.get("platform_id"):
        raise HTTPException(422, detail={"code": "PLATFORM_REQUIRED"})
    return values


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 요청별 조회 연결을 닫고 DB 오류를 서비스 오류로 반환한다.
@contextmanager
def report_cursor():
    try:
        with closing(connect()) as connection, connection.cursor() as cursor:
            yield cursor
    except (MySQLError, ValueError, OverflowError):
        raise HTTPException(503, detail={"code": "DB_UNAVAILABLE"}) from None


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 검증된 컬럼만 사용해 공통 범위와 조회 조건을 바인딩한다.
def select(cursor, table, columns, scope, condition="TRUE", params=(), suffix=""):
    predicates = "".join(f" AND `{column}` = %s" for column in scope)
    cursor.execute(
        f"SELECT {columns} FROM bank_analytics_db.`{table}` WHERE ({condition}){predicates} {suffix}",
        (*params, *scope.values()),
    )
    return cursor.fetchall()


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 조회 기간의 KST 경계를 정보계 UTC 시각으로 변환한다.
def utc_window(period: Period):
    start = datetime.combine(period.start_date, time.min) - SEOUL_OFFSET
    end = datetime.combine(period.end_date + timedelta(days=1), time.min) - SEOUL_OFFSET
    return start, end


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 기존 ETL의 지급 기준에 따라 성공한 입점사 이체를 완료일 기준으로 조회한다.
def completed_payouts(cursor, scope, period, columns, suffix=""):
    return select(
        cursor, "analytics_settlement", columns, scope,
        "recipient_type = 'MERCHANT' AND transfer_status = 'SUCCEEDED' "
        "AND completed_at >= %s AND completed_at < %s",
        utc_window(period), suffix,
    )


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 데이터 존재 여부와 아직 연결되지 않은 분석 기능의 상태를 표시한다.
@router.get("/status", response_model=Response[Readiness])
def get_status(scope: Access):
    where = filters(scope)
    with report_cursor() as cursor:
        available = bool(select(cursor, "analytics_payment", "1", where, suffix="LIMIT 1"))
        if not available:
            available = bool(select(cursor, "analytics_settlement", "1", where, suffix="LIMIT 1"))
    return Response(status="READY" if available else "NO_DATA", data=Readiness(data_available=available))


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 인가 범위에서 KST 기준 완료된 정보계 일자의 최신 관측과 적재 시각을 조회한다.
def latest_observation(cursor, where):
    yesterday = (datetime.now(UTC) + SEOUL_OFFSET).date() - timedelta(days=1)
    row = select(
        cursor, "analytics_merchant_daily",
        "MAX(stat_date) AS latest_observed_date, MAX(loaded_at) AS latest_observation_loaded_at",
        where, "stat_date <= %s AND industry IS NOT NULL AND gross_sales >= 0 AND transaction_count >= 0 "
        "AND (transaction_count > 0 OR gross_sales = 0)", (yesterday,),
    )[0]
    loaded = row["latest_observation_loaded_at"]
    return {
        "latest_observed_date": row["latest_observed_date"],
        "latest_observation_loaded_at": loaded.replace(tzinfo=UTC) if loaded is not None else None,
    }


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 기존 통계가 집계하는 결제·취소·지급 일자 중 최신일을 찾는다.
def latest_report_day(cursor, where, end_date):
    _, end = utc_window(Period(start_date=end_date, end_date=end_date))
    payment = select(
        cursor, "analytics_payment",
        "MAX(CASE WHEN payment_date <= %s THEN payment_date END) AS approved_day, "
        "MAX(CASE WHEN canceled_at < %s THEN canceled_at END) AS canceled",
        where, params=(end_date, end),
    )[0]
    payout = select(
        cursor, "analytics_settlement",
        "MAX(CASE WHEN transfer_status = 'SUCCEEDED' AND completed_at < %s "
        "THEN completed_at END) AS completed, "
        "MAX(CASE WHEN transfer_status IN ('FAILED', 'SUCCEEDED') AND scheduled_at < %s "
        "THEN scheduled_at END) AS scheduled",
        where, "recipient_type = 'MERCHANT'", (end, end),
    )[0]
    dates = [
        (timestamp + SEOUL_OFFSET).date()
        for timestamp in (payment["canceled"], payout["completed"], payout["scheduled"])
        if timestamp is not None
    ]
    if payment["approved_day"] is not None:
        dates.append(payment["approved_day"])
    return max(dates, default=None)


# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 시연 기간의 연속 결제·지급과 기존 30일보다 넓은 일별 결제 분포를 실제 적재본에서 확인한다.
def demo_period(cursor, where, observed_day):
    candidate = Period(start_date=date(2026, 10, 5), end_date=date(2026, 11, 29))
    if where or observed_day is None or observed_day < candidate.end_date:
        return None
    sales = select(
        cursor, "analytics_payment", "payment_date AS day, SUM(payment_amount) AS amount",
        where, "payment_date BETWEEN %s AND %s", (candidate.start_date, candidate.end_date),
        "GROUP BY payment_date",
    )
    recent_start = candidate.end_date - timedelta(days=29)
    if (len(sales) != 56
            or max(row["amount"] for row in sales) <= max(row["amount"] for row in sales if row["day"] >= recent_start)):
        return None
    payouts = completed_payouts(
        cursor, where, candidate, "DATE(completed_at + INTERVAL 9 HOUR) AS day",
        "GROUP BY day HAVING SUM(paid_amount) > 0",
    )
    return candidate if len(payouts) == 56 else None


# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 리포트와 금융 AI의 기본 기간을 동일한 정보계 조회 결과로 결정한다.
def default_report_period(cursor, where, observed_day):
    demo = demo_period(cursor, where, observed_day)
    if demo is not None:
        return demo
    report_day = latest_report_day(cursor, where, observed_day) if observed_day else None
    if report_day and (observed_day - report_day).days < 30:
        end = observed_day
    else:
        yesterday = (datetime.now(UTC) + SEOUL_OFFSET).date() - timedelta(days=1)
        end = latest_report_day(cursor, where, yesterday) or observed_day
    return Period(start_date=end - timedelta(days=29), end_date=end) if end else None


# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 인가 범위의 필터 목록과 기본 조회 시작일 및 종료일을 반환한다.
@router.get("/filters", response_model=Response[FilterOptions])
def get_filters(scope: Access):
    where = filters(scope)
    with report_cursor() as cursor:
        rows = select(
            cursor, "analytics_payment", "DISTINCT industry, platform_id, merchant_id", where
        )
        rows += select(
            cursor, "analytics_settlement", "DISTINCT industry, platform_id, merchant_id", where
        )
        observation = latest_observation(cursor, where)
        period = default_report_period(cursor, where, observation["latest_observed_date"])
    data = FilterOptions(
        default_start_date=period.start_date if period else None,
        default_end_date=period.end_date if period else None,
        **observation,
        industries=sorted({row["industry"] for row in rows if row["industry"]}),
        platforms=sorted({row["platform_id"] for row in rows if row["platform_id"]}),
        merchants=[
            Scope(platform_id=platform, merchant_id=merchant)
            for platform, merchant in sorted({
                (row["platform_id"], row["merchant_id"])
                for row in rows if row["platform_id"] and row["merchant_id"]
            })
        ],
    )
    return Response(status="READY" if rows or observation["latest_observed_date"] else "NO_DATA", data=data)


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 결제·취소·지급 원천에서 리포트 카드와 처리 품질 지표를 계산한다.
@router.get("/summary", response_model=Response[Summary])
def get_summary(period: ReportPeriod, scope: Access):
    where = filters(scope, period)
    start, end = utc_window(period)
    previous_days = (period.end_date - period.start_date).days + 1
    with report_cursor() as cursor:
        methods = select(
            cursor, "analytics_payment",
            "payment_method, COUNT(*) AS transaction_count, SUM(payment_amount) AS gross_sales, "
            "MAX(loaded_at) AS last_loaded_at", where, "payment_date BETWEEN %s AND %s",
            (period.start_date, period.end_date), "GROUP BY payment_method ORDER BY payment_method",
        )
        previous = select(
            cursor, "analytics_payment", "SUM(payment_amount) AS gross_sales", where,
            "payment_date BETWEEN %s AND %s",
            (period.start_date - timedelta(days=previous_days), period.start_date - timedelta(days=1)),
        )[0]["gross_sales"]
        cancellations = select(
            cursor, "analytics_payment",
            "COUNT(*) AS count, COALESCE(SUM(cancel_amount), 0) AS amount, MAX(loaded_at) AS last_loaded_at",
            where, "canceled_at >= %s AND canceled_at < %s", (start, end),
        )[0]
        payouts = completed_payouts(
            cursor, where, period,
            "paid_amount, loaded_at, TIMESTAMPDIFF(SECOND, approved_at, completed_at) AS seconds",
        )
        terminal = select(
            cursor, "analytics_settlement",
            "COUNT(*) AS count, COUNT(CASE WHEN transfer_status = 'FAILED' THEN 1 END) AS failed, "
            "MAX(loaded_at) AS last_loaded_at", where,
            "recipient_type = 'MERCHANT' AND transfer_status IN ('FAILED', 'SUCCEEDED') "
            "AND scheduled_at >= %s AND scheduled_at < %s", (start, end),
        )[0]
    gross = sum(row["gross_sales"] for row in methods)
    elapsed = [row["seconds"] for row in payouts if row["seconds"] is not None and row["seconds"] >= 0]
    loaded = [
        row["last_loaded_at"] for row in [*methods, cancellations, terminal]
        if row["last_loaded_at"] is not None
    ] + [row["loaded_at"] for row in payouts]
    sample_count = terminal["count"]
    data = Summary(
        gross_sales=str(gross), paid_amount=str(sum(row["paid_amount"] for row in payouts)),
        transaction_count=sum(row["transaction_count"] for row in methods),
        cancel_amount=str(cancellations["amount"]), cancel_count=cancellations["count"],
        gross_sales_change_ratio=float(calculate_growth_rate(gross, previous) / 100) if previous is not None and previous > 0 else None,
        failed_payout_count=terminal["failed"], terminal_payout_count=sample_count,
        failure_rate=terminal["failed"] / sample_count if sample_count else None,
        average_processing_seconds=sum(elapsed) / len(elapsed) if elapsed else None,
        median_processing_seconds=median(elapsed) if elapsed else None,
        processing_sample_count=len(elapsed),
        last_loaded_at=(max(loaded).replace(tzinfo=UTC) if loaded else None),
        payment_methods=[
            PaymentMethod(payment_method=row["payment_method"], transaction_count=row["transaction_count"],
                          gross_sales=str(row["gross_sales"]))
            for row in methods
        ],
    )
    metadata = Metadata(
        start_date=period.start_date, end_date=period.end_date,
        unavailable={"outstanding_amount": "HISTORICAL_BALANCE_UNAVAILABLE"},
    )
    return Response(
        status="READY" if methods or payouts or cancellations["count"] or sample_count else "NO_DATA",
        data=data, metadata=metadata,
    )


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: KST 결제 승인일과 이체 완료일로 일별 매출·지급 계열을 반환한다.
@router.get("/trends", response_model=Response[list[Point]])
def get_trends(period: ReportPeriod, scope: Access):
    where = filters(scope, period)
    with report_cursor() as cursor:
        sales = select(
            cursor, "analytics_payment", "payment_date AS day, SUM(payment_amount) AS amount",
            where, "payment_date BETWEEN %s AND %s", (period.start_date, period.end_date),
            "GROUP BY payment_date",
        )
        payouts = completed_payouts(
            cursor, where, period,
            "DATE(completed_at + INTERVAL 9 HOUR) AS day, SUM(paid_amount) AS amount",
            "GROUP BY day",
        )
    gross = {row["day"]: row["amount"] for row in sales}
    paid = {row["day"]: row["amount"] for row in payouts}
    points = [
        Point(date=day, gross_sales=str(gross.get(day, 0)), paid_amount=str(paid.get(day, 0)))
        for day in sorted(gross.keys() | paid.keys())
    ]
    return Response(
        status="READY" if points else "NO_DATA", data=points,
        metadata=Metadata(start_date=period.start_date, end_date=period.end_date),
    )


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 입점사 실지급액과 업종별 지급 비중을 조회한다.
@router.get("/settlements", response_model=Response[PayoutBreakdown])
def get_settlements(period: ReportPeriod, scope: Access):
    where = filters(scope, period)
    with report_cursor() as cursor:
        rows = completed_payouts(
            cursor, where, period, "industry, SUM(paid_amount) AS amount",
            "GROUP BY industry ORDER BY amount DESC, industry",
        )
    total = sum((row["amount"] for row in rows), Decimal(0))
    data = PayoutBreakdown(
        paid_amount=str(total),
        industry_breakdown=[
            IndustryPayout(industry=row["industry"], paid_amount=str(row["amount"]),
                           share=float(row["amount"] / total) if total else 0.0)
            for row in rows
        ],
    )
    return Response(
        status="READY" if rows else "NO_DATA", data=data,
        metadata=Metadata(start_date=period.start_date, end_date=period.end_date),
    )
