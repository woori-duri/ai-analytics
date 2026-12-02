# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 정보계 기본 통계와 저장된 미래 예측·이상징후·군집 분석을 Analytics API V2로 제공한다.
"""로컬 개발용 Analytics API V2 기본 통계 라우터."""

from datetime import date, timedelta
import json
from typing import Literal

import pymysql
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from analytics.db import connect
from analytics.clustering_store import ClusteringArtifactError, read_report
from analytics.anomaly import OUTPUT as ANOMALY_OUTPUT, source_as_of
from analytics.forecast import ARTIFACTS, load_payments, predict_saved
from analytics.public_fusion import predict_fusion
from analytics.statistics import PAYMENT_DIMENSIONS, Period, Statistics, fraction

import pandas as pd


app = FastAPI(title="우리두리정산 AI Analytics", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://localhost:8443", "https://127.0.0.1:8443",
                   "http://localhost:8443", "http://127.0.0.1:8443"],
    allow_methods=["GET"],
    allow_headers=["*"],
)
PREFIX = "/api/v1/analytics"
Grain = Literal["DAY", "WEEK", "MONTH", "QUARTER"]
Scope = Literal["ALL", "REAL", "SYNTHETIC", "UNKNOWN"]


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 명세의 코드와 실패 사유 형태로 오류를 반환한다.
def error(status, code, reason):
    return JSONResponse(status_code=status, content={"code": code, "fail_reason": reason})


@app.exception_handler(RequestValidationError)
async def invalid_query(_request: Request, _exc: RequestValidationError):
    return error(400, "INVALID_REQUEST", "요청 값 또는 기간이 올바르지 않습니다.")


@app.exception_handler(HTTPException)
async def http_error(_request: Request, exc: HTTPException):
    return error(exc.status_code, "INVALID_REQUEST", str(exc.detail))


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 조회 기간과 정보계에서 지원하는 필터를 검증한다.
def make_period(start_date, end_date, platform_id=None, merchant_id=None, industry=None,
                data_scope="ALL"):
    if data_scope != "ALL":
        raise HTTPException(400, "정보계에 data_scope 구분값이 없어 ALL만 조회할 수 있습니다.")
    if any(value is not None and not value.strip()
           for value in (platform_id, merchant_id, industry)):
        raise HTTPException(400, "빈 필터 값은 사용할 수 없습니다.")
    try:
        return Period(start_date, end_date, industry, platform_id, merchant_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 요청별 정보계 연결을 닫고 DB 오류를 계약 형식으로 처리한다.
def read_statistics(callback):
    try:
        connection = connect()
    except (pymysql.MySQLError, ValueError):
        return error(500, "INTERNAL_ERROR", "정보계 DB 조회에 실패했습니다.")
    try:
        with connection:
            return jsonable_encoder(callback(Statistics(connection)))
    except pymysql.MySQLError:
        return error(500, "INTERNAL_ERROR", "정보계 DB 조회에 실패했습니다.")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


def amount(value):
    return int(value) if value is not None else 0


def percent(numerator, denominator):
    ratio = fraction(numerator, denominator)
    return float(ratio * 100) if ratio is not None else None


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 기존 승인일 집계에서 매출과 직전 동일 길이 기간의 증감률을 구성한다.
def sales(stats, period):
    current = stats.payment_overview(period)
    days = (period.end - period.start).days + 1
    previous = Period(period.start - timedelta(days=days), period.start - timedelta(days=1),
                      period.industry, period.platform_id, period.merchant_id)
    prior = stats.payment_overview(previous)
    gross, canceled = amount(current["approved_amount"]), amount(current["canceled_amount"])
    prior_net = amount(prior["approved_amount"]) - amount(prior["canceled_amount"])
    return {
        "gross_sales": gross, "cancel_amount": canceled, "net_sales": gross - canceled,
        "transaction_count": current["transaction_count"],
        "cancel_count": current["canceled_count"] or 0,
        "average_payment_amount": float(current["average_payment_amount"])
        if current["average_payment_amount"] is not None else None,
        "sales_growth_rate": percent(gross - canceled - prior_net, prior_net)
        if prior_net > 0 else None,
        "transaction_growth_rate": percent(
            current["transaction_count"] - prior["transaction_count"],
            prior["transaction_count"]),
    }


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 실제 결제가 있는 집계 구간을 V2 기간별 매출 목록으로 변환한다.
def payment_items(stats, period, group_by):
    rows = stats.payment_series(period, group_by.lower())
    items = []
    for row in rows:
        start = row["period_start"]
        if group_by == "DAY":
            end = start
        elif group_by == "WEEK":
            end = start + timedelta(days=6)
        elif group_by == "MONTH":
            end = date(start.year + (start.month == 12), start.month % 12 + 1, 1) - timedelta(days=1)
        else:
            month = start.month + 3
            end = date(start.year + (month > 12), (month - 1) % 12 + 1, 1) - timedelta(days=1)
        selected = Period(max(start, period.start), min(end, period.end),
                          period.industry, period.platform_id, period.merchant_id)
        items.append({"period": start.isoformat(), **sales(stats, selected)})
    return items


def envelope(stats, items, table="analytics_payment"):
    return {"items": items, "data_as_of": stats.data_as_of(table)}


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 예정과 성공 지급의 서로 다른 기준일을 V2 정산 시계열로 결합한다.
def settlement_items(stats, period, group_by, recipient_type=None):
    result = stats.settlement_series(period, group_by.lower(), recipient_type)
    rows = {}
    for row in result["scheduled"]:
        rows[row["period_start"]] = {
            "period": row["period_start"].isoformat(),
            "scheduled_amount": amount(row["scheduled_amount"]),
            "paid_amount": 0, "settlement_count": row["scheduled_count"],
            "completion_rate": None, "outstanding_amount": None, "delayed_count": None,
            "held_amount": amount(row["held_amount"]), "platform_fee_amount": None,
            "pg_fee_amount": None,
        }
    for row in result["completed"]:
        item = rows.setdefault(row["period_start"], {
            "period": row["period_start"].isoformat(), "scheduled_amount": 0,
            "paid_amount": 0, "settlement_count": 0, "completion_rate": None,
            "outstanding_amount": None, "delayed_count": None, "held_amount": None,
            "platform_fee_amount": None, "pg_fee_amount": None,
        })
        item["paid_amount"] = amount(row["paid_amount"])
        item["platform_fee_amount"] = amount(row["platform_fee_amount"])
    return [rows[key] for key in sorted(rows)]


@app.get("/health")
def health_check():
    return {"status": "ok"}


# 담당자: AI analytics | 날짜: 2026-12-02 | 기능: 상대 기간 조회 결과가 없을 때 실제 결제 데이터 보유 기간을 안내합니다.
@app.get(PREFIX + "/coverage")
def payment_coverage():
    def build(stats):
        row = stats._fetch("SELECT MIN(DATE(DATE_ADD(payment_at, INTERVAL 9 HOUR))) AS start_date, "
                           "MAX(DATE(DATE_ADD(payment_at, INTERVAL 9 HOUR))) AS end_date "
                           "FROM bank_analytics_db.analytics_payment", ())[0]
        return {"start_date": row["start_date"].isoformat() if row["start_date"] else None,
                "end_date": row["end_date"].isoformat() if row["end_date"] else None}
    return read_statistics(build)


@app.get(PREFIX + "/summary")
def summary(start_date: date, end_date: date, platform_id: str | None = None,
            merchant_id: str | None = None):
    period = make_period(start_date, end_date, platform_id, merchant_id)

    def build(stats):
        result = stats.settlement_summary(period)
        scheduled, completed = result["scheduled"], result["completed"]
        return {
            "sales": sales(stats, period),
            "settlements": {
                "scheduled_amount": amount(scheduled["scheduled_amount"]),
                "paid_amount": amount(completed["paid_amount"]),
                "settlement_count": scheduled["scheduled_count"],
                "completion_rate": None, "outstanding_amount": None,
                "delayed_count": None,
                "held_amount": amount(scheduled["held_amount"])
                if scheduled["scheduled_count"] else None,
                "platform_fee_amount": amount(completed["platform_fee_paid_amount"])
                if completed["paid_count"] else None,
                "pg_fee_amount": None,
            },
            "data_as_of": stats.data_as_of("analytics_payment", "analytics_settlement"),
        }

    return read_statistics(build)


@app.get(PREFIX + "/payments")
def payments(start_date: date, end_date: date, platform_id: str | None = None,
             merchant_id: str | None = None, industry: str | None = None,
             data_scope: Scope = "ALL", group_by: Grain = "DAY"):
    period = make_period(start_date, end_date, platform_id, merchant_id, industry, data_scope)
    return read_statistics(lambda stats: envelope(stats, payment_items(stats, period, group_by)))


@app.get(PREFIX + "/settlements")
def settlements(start_date: date, end_date: date, platform_id: str | None = None,
                merchant_id: str | None = None, group_by: Grain = "DAY",
                recipient_type: Literal["PLATFORM", "MERCHANT"] | None = None):
    period = make_period(start_date, end_date, platform_id, merchant_id)
    return read_statistics(lambda stats: envelope(
        stats, settlement_items(stats, period, group_by, recipient_type), "analytics_settlement"))


@app.get(PREFIX + "/deposits")
def deposits(start_date: date, end_date: date, platform_id: str | None = None,
             pg_id: str | None = None):
    period = make_period(start_date, end_date, platform_id)
    if pg_id is not None and not pg_id.strip():
        raise HTTPException(400, "빈 pg_id는 사용할 수 없습니다.")

    def build(stats):
        rows = stats.deposit_by_pg(period, pg_id)
        return envelope(stats, [{
            "pg_id": row["pg_id"],
            "deposit_amount": amount(row["deposit_amount"]),
            "reserved_amount": amount(row["reserved_amount"]),
            "paid_amount": amount(row["paid_amount"]),
            "returned_amount": amount(row["returned_amount"]),
            "unsettled_amount": amount(row["unsettled_amount"])
            if row["unsettled_amount"] is not None else None,
            "available_amount": amount(row["available_amount"])
            if row["available_amount"] is not None else None,
            "payment_count": None,
        } for row in rows], "analytics_deposit")

    return read_statistics(build)


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 산업·플랫폼·입점사별 기존 결제 집계를 V2 목록으로 변환한다.
def grouped_sales(stats, period, dimensions):
    items = []
    for row in stats.cross_analysis(period, dimensions):
        values = {name: row[name] for name in dimensions}
        if any(value is None for value in values.values()):
            continue
        selected = Period(period.start, period.end, values.get("industry", period.industry),
                          values.get("platform_id", period.platform_id),
                          values.get("merchant_id", period.merchant_id))
        items.append({**values, **sales(stats, selected)})
    return items


@app.get(PREFIX + "/industries")
def industries(start_date: date, end_date: date, platform_id: str | None = None,
               merchant_id: str | None = None, industry: str | None = None,
               data_scope: Scope = "ALL"):
    period = make_period(start_date, end_date, platform_id, merchant_id, industry, data_scope)
    return read_statistics(lambda stats: envelope(
        stats, grouped_sales(stats, period, ("industry",))))


@app.get(PREFIX + "/platforms")
def platforms(start_date: date, end_date: date, platform_id: str | None = None,
              industry: str | None = None, data_scope: Scope = "ALL"):
    period = make_period(start_date, end_date, platform_id, industry=industry,
                         data_scope=data_scope)
    return read_statistics(lambda stats: envelope(
        stats, grouped_sales(stats, period, ("platform_id",))))


@app.get(PREFIX + "/merchants")
def merchants(start_date: date, end_date: date, platform_id: str | None = None,
              industry: str | None = None, data_scope: Scope = "ALL"):
    period = make_period(start_date, end_date, platform_id, industry=industry,
                         data_scope=data_scope)
    return read_statistics(lambda stats: envelope(
        stats, grouped_sales(stats, period, ("platform_id", "merchant_id"))))


@app.get(PREFIX + "/merchants/{merchant_id}/sales")
def merchant_sales(merchant_id: str, start_date: date, end_date: date,
                   platform_id: str | None = None, group_by: Grain = "DAY"):
    period = make_period(start_date, end_date, platform_id, merchant_id)
    return read_statistics(lambda stats: envelope(stats, payment_items(stats, period, group_by)))


@app.get(PREFIX + "/merchants/{merchant_id}/settlements")
def merchant_settlements(merchant_id: str, start_date: date, end_date: date,
                         platform_id: str | None = None, group_by: Grain = "DAY"):
    period = make_period(start_date, end_date, platform_id, merchant_id)
    return read_statistics(lambda stats: envelope(
        stats, settlement_items(stats, period, group_by), "analytics_settlement"))


@app.get(PREFIX + "/payment-methods")
def payment_methods(start_date: date, end_date: date, platform_id: str | None = None,
                    merchant_id: str | None = None, industry: str | None = None,
                    data_scope: Scope = "ALL"):
    period = make_period(start_date, end_date, platform_id, merchant_id, industry, data_scope)

    def build(stats):
        rows = stats.cross_analysis(period, ("payment_method",))
        total = sum(row["transaction_count"] for row in rows)
        return envelope(stats, [{
            "payment_method": row["payment_method"],
            "transaction_count": row["transaction_count"],
            "gross_sales": amount(row["approved_amount"]),
            "share_rate": percent(row["transaction_count"], total),
        } for row in rows])

    return read_statistics(build)


@app.get(PREFIX + "/breakdown")
def breakdown(start_date: date, end_date: date,
              group_by: list[str] = Query(..., min_length=1, max_length=2),
              platform_id: str | None = None, merchant_id: str | None = None,
              industry: str | None = None, data_scope: Scope = "ALL",
              region: str | None = None, hour: int | None = None,
              weekday: str | None = None, payment_method: str | None = None,
              card_issuer: str | None = None, card_type: str | None = None,
              card_owner_type: str | None = None, installment_months: int | None = None,
              easy_pay_provider: str | None = None, channel: str | None = None):
    period = make_period(start_date, end_date, platform_id, merchant_id, industry, data_scope)
    unsupported = (region, hour, weekday, payment_method, card_issuer, card_type,
                   card_owner_type, installment_months, easy_pay_provider, channel)
    if any(value is not None for value in unsupported):
        raise HTTPException(400, "요청한 교차 분석 필터는 현재 통계 모듈에서 지원하지 않습니다.")
    if len(set(group_by)) != len(group_by) or any(x not in PAYMENT_DIMENSIONS for x in group_by):
        raise HTTPException(400, "지원하지 않는 교차 분석 차원입니다.")

    def build(stats):
        rows = stats.cross_analysis(period, group_by)
        total = sum(row["transaction_count"] for row in rows)
        return envelope(stats, [{
            "dimension_values": [{"dimension": name,
                                  "value": str(row[name]) if row[name] is not None else None}
                                 for name in group_by],
            "transaction_count": row["transaction_count"],
            "gross_sales": amount(row["approved_amount"]),
            "share_rate": percent(row["transaction_count"], total),
            "average_payment_amount": float(row["average_payment_amount"])
            if row["average_payment_amount"] is not None else None,
        } for row in rows])

    return read_statistics(build)


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 저장된 예측 모델과 최신 정보계 데이터를 확인해 계약된 일별 예측 응답을 제공한다.
@app.get(PREFIX + "/predictions")
def predictions(start_date: date, end_date: date,
                metric: Literal["GROSS_SALES", "TRANSACTION_COUNT"],
                horizon_days: int = Query(7, ge=1, le=30),
                platform_id: str | None = None, merchant_id: str | None = None,
                industry: str | None = None, data_scope: Scope = "ALL"):
    make_period(start_date, end_date, platform_id, merchant_id, industry, data_scope)
    if horizon_days not in (7, 30):
        raise HTTPException(400, "학습된 예측 기간은 7일과 30일입니다.")
    if merchant_id is not None or (platform_id is not None and industry is not None):
        return error(422, "INSUFFICIENT_DATA", "해당 복합 분석 단위의 학습 모델이 없습니다.")
    path = ARTIFACTS / "models" / "metadata.json"
    if not path.is_file():
        return error(422, "INSUFFICIENT_DATA", "모델이 아직 학습되지 않았습니다.")
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return error(500, "INTERNAL_ERROR", "모델 메타데이터를 읽을 수 없습니다.")
    if (start_date.isoformat() != metadata["training_start_date"] or
            end_date.isoformat() != metadata["training_end_date"]):
        return error(422, "INSUFFICIENT_DATA",
                     "요청 기간과 일치하는 저장 모델이 없습니다. 해당 기간으로 재학습이 필요합니다.")
    unit_type = "PLATFORM" if platform_id else "INDUSTRY" if industry else "ALL"
    unit_id = platform_id or industry
    try:
        frame = load_payments()
        result = predict_saved(metadata, frame, unit_type, unit_id, metric, horizon_days)
        record = metadata['units'][f"{unit_type}:{unit_id or 'ALL'}"]['metrics'][metric]
        result['evaluation'] = {
            'selected_model': record['selected'][str(horizon_days)].get('model'),
            'models': [{'model': name, **scores[str(horizon_days)]}
                       for name, scores in record['models'].items()
                       if scores.get(str(horizon_days))],
        }
        return jsonable_encoder(result)
    except pymysql.MySQLError:
        return error(500, "INTERNAL_ERROR", "정보계 DB 조회에 실패했습니다.")
    except ValueError as exc:
        return error(422, "INSUFFICIENT_DATA", str(exc))
    except (OSError, KeyError):
        return error(500, "INTERNAL_ERROR", "저장된 모델을 읽을 수 없습니다.")


# 담당자: AI analytics | 날짜: 2026-12-02 | 기능: 저장된 공휴일·기상 융합 모델의 실제 예측 결과를 조회합니다.
@app.get(PREFIX + "/public-fusion")
def public_fusion_report(metric: Literal["GROSS_SALES", "TRANSACTION_COUNT"],
                         horizon_days: int = Query(7)):
    if horizon_days not in (7, 30):
        raise HTTPException(400, "예측 기간은 7일 또는 30일이어야 합니다.")
    path = ARTIFACTS / "models" / "metadata.json"
    if not path.is_file():
        return error(422, "INSUFFICIENT_DATA", "저장된 기본 예측 모델이 없습니다.")
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
        result = predict_fusion(metadata, load_payments(), metric, horizon_days)
        if result is None:
            return error(422, "INSUFFICIENT_DATA", "요청 지표의 저장된 공공데이터 융합 모델이 없습니다.")
        manifest = json.loads((ARTIFACTS / 'public_data' / 'selection.json').read_text(encoding='utf-8'))
        chosen = manifest['selection'][f'{metric}:{horizon_days}']
        result['evaluation'] = {'variant': chosen['variant'], 'model': chosen['model'],
                                'validation': chosen['validation'], 'test': chosen['test']}
        return jsonable_encoder(result)
    except pymysql.MySQLError:
        return error(500, "INTERNAL_ERROR", "정보계 DB 조회에 실패했습니다.")
    except (OSError, ValueError, KeyError):
        return error(422, "INSUFFICIENT_DATA", "저장된 공공데이터 융합 결과를 읽을 수 없습니다.")


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 학습된 탐지 산출물과 실제 정보계 기준일을 확인해 API 응답을 구성한다.
def anomaly_results():
    path = ANOMALY_OUTPUT / "metadata.json"
    if not path.is_file():
        return None, None, error(422, "INSUFFICIENT_DATA", "이상징후 모델이 아직 학습되지 않았습니다.")
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if source_as_of() != metadata["data_as_of"]:
            return None, None, error(422, "INSUFFICIENT_DATA", "정보계 데이터가 변경되어 재학습이 필요합니다.")
        rows = pd.read_csv(ANOMALY_OUTPUT / "detections.csv")
        return metadata, rows, None
    except pymysql.MySQLError:
        return None, None, error(500, "INTERNAL_ERROR", "정보계 DB 조회에 실패했습니다.")
    except (OSError, ValueError, KeyError):
        return None, None, error(500, "INTERNAL_ERROR", "이상징후 산출물을 읽을 수 없습니다.")


def anomaly_item(row):
    return {"anomaly_id": str(row.anomaly_id), "detected_at": row.detected_at,
            "platform_id": str(row.platform_id),
            "merchant_id": None if pd.isna(row.merchant_id) else str(row.merchant_id),
            "metric": row.metric, "observed_value": float(row.observed_value),
            "baseline_value": None if pd.isna(row.baseline_value) else float(row.baseline_value),
            "score": float(row.score), "reason": row.reason}


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: V2 기간·플랫폼·입점사·업종 필터로 실제 DB 기반 탐지 목록을 반환한다.
@app.get(PREFIX + "/anomalies")
def anomalies(start_date: date, end_date: date, platform_id: str | None = None,
              merchant_id: str | None = None, industry: str | None = None,
              data_scope: Scope = "ALL"):
    make_period(start_date, end_date, platform_id, merchant_id, industry, data_scope)
    if merchant_id and not platform_id:
        raise HTTPException(400, "입점사 조회에는 플랫폼 코드가 필요합니다.")
    metadata, rows, failure = anomaly_results()
    if failure is not None:
        return failure
    kst_day = (pd.to_datetime(rows.detected_at, utc=True) + pd.Timedelta(hours=9)).dt.date
    rows = rows.loc[(kst_day >= start_date) & (kst_day <= end_date)]
    for column, value in (("platform_id", platform_id), ("merchant_id", merchant_id),
                          ("industry", industry)):
        if value is not None:
            rows = rows.loc[rows[column] == value]
    return {"items": [anomaly_item(row) for row in rows.itertuples(index=False)],
            "model_version": metadata["model_version"],
            "data_as_of": metadata["data_as_of"]}


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: V2 탐지 ID로 실제 저장 결과의 근거와 점수를 조회한다.
@app.get(PREFIX + "/anomalies/{anomaly_id}")
def anomaly_detail(anomaly_id: str):
    metadata, rows, failure = anomaly_results()
    if failure is not None:
        return failure
    selected = rows.loc[rows.anomaly_id == anomaly_id]
    if selected.empty:
        return error(404, "NOT_FOUND", "이상징후를 찾을 수 없습니다.")
    item = anomaly_item(selected.iloc[0])
    return {key: item[key] for key in ("anomaly_id", "metric", "observed_value",
                                       "baseline_value", "score", "reason")} | {
        "model_version": metadata["model_version"], "data_as_of": metadata["data_as_of"]}


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 저장된 최신 군집 리포트에서 공개 조회 필드와 분석 유형별 상세를 구성한다.
def cluster_results(family):
    try:
        _, report = read_report(family)
        if report["status"] == "insufficient_data":
            return error(422, "INSUFFICIENT_DATA", "학습 데이터가 부족해 제공할 군집 결과가 없습니다.")
        if report["status"] != "ready":
            raise ValueError("알 수 없는 군집 학습 상태")

        fields = ("cluster_id", "name", "count", "share", "numeric", "categorical_counts",
                  "description", "insight")
        if family == "merchant":
            fields += ("merchants",)
        result = {
            "training_start_date": report["start_date"],
            "training_end_date": report["end_date"],
            "data_as_of": report["data_as_of"],
            "model_version": report["run_id"],
            "sample_count": report["rows"],
            "items": [{key: cluster[key] for key in fields} for cluster in report["clusters"]],
        }
        if family == "payment":
            result["industry_distribution"] = [
                {"industry": row["industry"], "cluster_id": row["cluster"],
                 "count": row["count"], "share_within_industry": row["share_within_industry"]}
                for row in report["industry_distribution"]
            ]
        return JSONResponse(content=result)
    except ClusteringArtifactError as exc:
        if isinstance(exc.__cause__, FileNotFoundError):
            return error(422, "INSUFFICIENT_DATA", "저장된 군집 결과가 없습니다. 배치 학습이 필요합니다.")
        return error(500, "INTERNAL_ERROR", "저장된 군집 결과를 읽을 수 없습니다.")
    except (KeyError, TypeError, ValueError):
        return error(500, "INTERNAL_ERROR", "저장된 군집 결과를 읽을 수 없습니다.")


@app.get(PREFIX + "/clusters/merchants", operation_id="get_merchant_clusters")
def merchant_clusters():
    return cluster_results("merchant")


@app.get(PREFIX + "/clusters/payments", operation_id="get_payment_clusters")
def payment_clusters():
    return cluster_results("payment")
