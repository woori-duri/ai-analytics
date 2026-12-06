# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: Spring 로그인 세션을 검증하고 은행 리포트 API를 제공한다.
"""Session-authenticated bank reports."""

import os
from typing import Annotated

import requests
from fastapi import APIRouter, Depends, HTTPException, Query, Request

from analytics.api.reports import (
    Access, ReportPeriod, Scope, bank_roles, get_filters,
)
from analytics.report_models import (
    AnalysisResult, AnomalyData, AssociationData, ForecastPeriod, ForecastPoint, MerchantCluster,
    PaymentCluster, get_anomaly_report, get_association_report, get_forecast_report,
    get_merchant_report, get_model_report, get_payment_report, get_statistics_report,
)

router = APIRouter(prefix="/api/bank-reports", tags=["bank reports"])
internal_router = APIRouter(prefix="/api/analytics", tags=["analytics"])
AUTH_COOKIE = "WOORIDURI_AUTH"


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 기존 Spring 인증 API로 쿠키의 유효성과 은행 역할을 확인한다.
def bank_scope(request: Request) -> Scope:
    token = request.cookies.get(AUTH_COOKIE)
    if not token:
        raise HTTPException(401, detail="로그인이 필요합니다.")
    url = os.getenv("ANALYTICS_SPRING_URL", "http://127.0.0.1:8080").rstrip("/")
    try:
        response = requests.get(
            f"{url}/api/auth/me", cookies={AUTH_COOKIE: token}, timeout=5, allow_redirects=False,
        )
        if response.status_code == 401:
            raise HTTPException(401, detail="로그인이 만료되었습니다.")
        if response.status_code == 403:
            raise HTTPException(403, detail="은행 리포트 권한이 필요합니다.")
        if response.status_code != 200:
            raise HTTPException(503, detail="로그인 서버에 연결할 수 없습니다.")
        user = response.json()
    except (requests.RequestException, ValueError):
        raise HTTPException(503, detail="로그인 서버에 연결할 수 없습니다.") from None

    if not isinstance(user, dict) or user.get("role") not in bank_roles:
        raise HTTPException(403, detail="은행 리포트 권한이 필요합니다.")
    return Scope()


BankScope = Annotated[Scope, Depends(bank_scope)]


@router.get("/filters")
def bank_filters(scope: BankScope):
    return get_filters(scope)


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 조회 조건에 맞는 기본 통계와 시계열 및 지급 비중을 반환한다.
@router.get("/statistics")
def bank_statistics(period: ReportPeriod, scope: BankScope):
    return get_statistics_report(period, scope).data


@router.get("/models")
def bank_models(period: ReportPeriod, scope: BankScope):
    return get_model_report(period, scope)


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: Spring이 전달한 내부 인증 및 범위로 통계 리포트를 조회한다.
@internal_router.get("/statistics")
def internal_statistics(period: ReportPeriod, scope: Access):
    return bank_statistics(period, scope)


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: Spring이 전달한 내부 인증 및 범위로 분석 리포트를 조회한다.
@internal_router.get("/models")
def internal_models(period: ReportPeriod, scope: Access):
    return get_model_report(period, scope)


@internal_router.get("/forecast")
def internal_forecast(
    period: Annotated[ForecastPeriod, Query()], scope: Access,
) -> AnalysisResult[list[ForecastPoint]]:
    return get_forecast_report(period, scope)


@internal_router.get("/anomalies")
def internal_anomalies(period: ReportPeriod, scope: Access) -> AnalysisResult[AnomalyData]:
    return get_anomaly_report(period, scope)


@internal_router.get("/merchant-clustering")
def internal_merchant_clustering(period: ReportPeriod, scope: Access) -> AnalysisResult[list[MerchantCluster]]:
    return get_merchant_report(period, scope)


@internal_router.get("/payment-clustering")
def internal_payment_clustering(period: ReportPeriod, scope: Access) -> AnalysisResult[list[PaymentCluster]]:
    return get_payment_report(period, scope)


@internal_router.get("/association-rules")
def internal_association_rules(period: ReportPeriod, scope: Access) -> AnalysisResult[AssociationData]:
    return get_association_report(period, scope)
