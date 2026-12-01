# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 정보계 결제를 조회하고 입점사와 개별 결제의 군집 학습 변수와 전처리를 구성한다.
"""결제 군집의 데이터 조회와 특성 구성."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

from analytics.db import connect


MERCHANT_KEY = ["platform_id", "merchant_id"]
MERCHANT_FEATURES = [
    "total_amount", "transaction_count", "industry_amount_index", "growth_rate",
    "volatility", "active_day_rate", "cancel_rate", "credit_share",
    "installment_share", "easy_pay_share", "woori_share",
]
PAYMENT_NUMERIC = ["amount", "industry_amount_index", "installment_months"]
PAYMENT_CATEGORICAL = [
    "time_band", "weekday", "payment_method", "card_type", "card_owner_type",
    "card_issuer",
]
DEFINITIONS = {
    "merchant_key": "플랫폼 코드와 입점사 코드의 조합",
    "total_amount": "관측 기간 승인 원금 합계(KRW)",
    "industry_amount_index": "객단가를 동일 업종 중앙값으로 나눈 값. 유효 표본 3개 미만 업종은 전체 중앙값 사용. 입점사는 대표 업종과 입점사 객단가 기준",
    "growth_rate": "전·후반 동일 수의 전체 거래 관측일 기준 순결제액 변화율. 홀수면 가운데 날 제외. 입점사 거래일이 각 구간 3일 이상이고 전반 순결제액이 양수일 때만 산정",
    "volatility": "입점사 순결제액의 관측일 기준 모집단 표준편차 / 평균. 거래일 5일 이상이고 평균이 양수일 때 산정. 전체 거래 관측일 중 입점사 거래가 없으면 0",
    "active_day_rate": "입점사 거래일 수 / 전체 결제 테이블에서 거래가 관측된 날짜 수",
    "cancel_rate": "취소 금액이 양수인 결제 건수 / 전체 결제 건수",
    "credit_share": "신용카드 결제 건수 / 유형이 확인된 카드 결제 건수",
    "installment_share": "2개월 이상 할부 건수 / 할부 개월 수가 확인된 카드 결제 건수",
    "easy_pay_share": "간편결제 건수 / 결제 수단이 확인된 건수",
    "woori_share": "우리카드 결제 건수 / 발급사가 확인된 카드 결제 건수",
    "time_band": "UTC 결제 시각을 KST로 환산한 6시간 단위 시간대",
    "coverage": "수집된 결제 행 기준. 전체 거래가 없는 달력일은 거래 관측 여부가 불명확해 일간 지표의 분모에서 제외",
}


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 공통 연결로 개인·계좌 정보 없이 학습에 필요한 정보계 결제 컬럼만 조회한다.
def load_payments():
    with connect() as connection, connection.cursor() as cursor:
        cursor.execute("""
            SELECT payment_record_id, platform_id, merchant_id, industry,
                   payment_amount, cancel_amount, payment_method, card_issuer,
                   card_type, card_owner_type, installment_months,
                   easy_pay_provider, payment_at, payment_date, loaded_at, is_synthetic
            FROM bank_analytics_db.analytics_payment
            ORDER BY payment_date, payment_record_id
        """)
        return pd.DataFrame(cursor.fetchall())


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 중복 식별자와 필수값을 검증하고 거래를 보존한 채 범주와 카드 지표를 정규화한다.
def prepare_payments(raw):
    if raw.empty:
        raise ValueError("결제 학습 데이터가 없습니다.")
    frame = raw.copy()
    if frame.payment_record_id.isna().any() or frame.payment_record_id.duplicated().any():
        raise ValueError("결제 식별자에 결측 또는 중복이 있습니다.")
    for column in ("payment_amount", "cancel_amount", "installment_months"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    required = frame[["payment_amount", "cancel_amount"]].to_numpy(dtype=float)
    if not np.isfinite(required).all() or (required < 0).any():
        raise ValueError("필수 결제 금액에 결측 또는 잘못된 값이 있습니다.")
    frame["payment_date"] = pd.to_datetime(frame.payment_date, errors="coerce").dt.normalize()
    frame["loaded_at"] = pd.to_datetime(frame.loaded_at, errors="coerce", utc=True)
    if frame.payment_date.isna().any() or frame.loaded_at.isna().any():
        raise ValueError("필수 결제일 또는 적재 시각에 잘못된 값이 있습니다.")
    for column in ("platform_id", "merchant_id", "industry", "payment_method",
                   "card_issuer", "card_type", "card_owner_type", "easy_pay_provider"):
        frame[column] = frame[column].astype("string").str.strip().replace("", pd.NA)
    has_card = frame.payment_method.eq("CARD").fillna(False)
    has_card |= frame[["card_issuer", "card_type", "card_owner_type"]].notna().any(axis=1)
    frame["installment_months"] = frame.installment_months.where(has_card)
    frame["credit"] = frame.card_type.eq("CREDIT").astype("Float64")
    frame["installment"] = frame.installment_months.ge(2).astype(float).where(
        frame.installment_months.notna())
    frame["easy_pay"] = frame.payment_method.eq("EASY_PAY") | frame.easy_pay_provider.notna()
    frame["easy_pay"] = frame.easy_pay.astype("Float64")
    frame["woori"] = frame.card_issuer.eq("WOORI").astype("Float64")
    frame["cancelled"] = frame.cancel_amount.gt(0)
    frame["net_amount"] = frame.payment_amount - frame.cancel_amount
    return frame


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 소표본 업종을 전체 기준으로 보정하고 관측 금액을 양의 중앙값으로 나눈다.
def industry_index(amount, industry):
    grouped = amount.groupby(industry, dropna=True)
    local = grouped.transform("median").where(grouped.transform("size").ge(3))
    overall = amount.median()
    baseline = local.where(local.gt(0), overall)
    return amount.div(baseline.where(baseline.gt(0)))


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 전체 거래 관측일과 입점사별 일간 순결제액을 이용해 규모·추이·수단 비중을 계산한다.
def merchant_features(payments):
    dates = pd.DatetimeIndex(payments.payment_date.unique()).sort_values()
    half = len(dates) // 2
    rows = []
    for (platform, merchant), group in payments.dropna(subset=MERCHANT_KEY).groupby(MERCHANT_KEY):
        daily = group.groupby("payment_date").net_amount.sum()
        observed = daily.reindex(dates, fill_value=0)
        early, late = dates[:half], dates[len(dates) - half:]
        previous = observed.reindex(early).sum()
        enough_growth = daily.index.isin(early).sum() >= 3 and daily.index.isin(late).sum() >= 3
        average = observed.mean()
        modes = group.industry.mode()
        rows.append({
            "platform_id": platform, "merchant_id": merchant,
            "industry": modes.iloc[0] if len(modes) else None,
            "total_amount": group.payment_amount.sum(), "transaction_count": len(group),
            "average_amount": group.payment_amount.mean(),
            "growth_rate": observed.reindex(late).sum() / previous - 1
            if enough_growth and previous > 0 else np.nan,
            "volatility": observed.std(ddof=0) / average
            if len(daily) >= 5 and average > 0 else np.nan,
            "active_day_rate": len(daily) / len(dates), "cancel_rate": group.cancelled.mean(),
            "credit_share": group.credit.mean(), "installment_share": group.installment.mean(),
            "easy_pay_share": group.easy_pay.mean(), "woori_share": group.woori.mean(),
        })
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("식별 가능한 입점사 결제가 없습니다.")
    frame["industry_amount_index"] = industry_index(frame.average_amount, frame.industry)
    return frame


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 개별 결제의 KST 시간대와 업종 대비 금액을 만들고 식별자를 결과 연결에만 보존한다.
def payment_features(payments):
    frame = payments[["payment_record_id", "industry", "payment_method", "card_type",
                      "card_owner_type", "card_issuer", "installment_months", "easy_pay"]].copy()
    local = pd.to_datetime(payments.payment_at, errors="coerce", utc=True) + pd.Timedelta(hours=9)
    frame["time_band"] = (local.dt.hour // 6 * 6).astype("Int64").astype("string")
    frame["weekday"] = local.dt.day_of_week.astype("Int64").astype("string")
    frame["amount"] = payments.payment_amount
    frame["industry_amount_index"] = industry_index(frame.amount, frame.industry)
    return frame


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 과다 결측·상수·중복 특성을 제외하고 수치 로그 및 범주 블록 가중치가 적용된 전처리를 학습한다.
def fit_preprocessor(frame, numeric, categorical):
    selected, excluded = [], {}
    for column in [*numeric, *categorical]:
        values = frame[column]
        if values.notna().mean() < 0.5:
            excluded[column] = "유효값 50% 미만"
        elif values.nunique() <= 1:
            excluded[column] = "상수 또는 유효값 부족"
        else:
            for previous in selected:
                if (column in numeric and previous in numeric
                        and abs(values.corr(frame[previous], method="spearman")) >= 0.95):
                    excluded[column] = f"{previous}와 절대 Spearman 상관 0.95 이상"
                    break
                if (column in categorical and previous in categorical
                        and np.array_equal(pd.factorize(values)[0], pd.factorize(frame[previous])[0])):
                    excluded[column] = f"{previous}와 동일한 범주 구분"
                    break
            else:
                selected.append(column)
    if not selected:
        raise ValueError("군집 학습에 사용할 유효한 변수가 없습니다.")
    log_columns = {"amount", "total_amount", "transaction_count", "industry_amount_index",
                   "installment_months", "volatility"}
    transformers, weights = [], {}
    for column in selected:
        if column in numeric:
            steps = [SimpleImputer(strategy="median")]
            if column in log_columns:
                steps.append(FunctionTransformer(np.log1p, feature_names_out="one-to-one"))
            steps.append(RobustScaler())
            pipeline = make_pipeline(*steps)
        else:
            pipeline = make_pipeline(
                SimpleImputer(missing_values=pd.NA, strategy="constant", fill_value="UNKNOWN"),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            )
            # 한 범주형 변수의 불일치가 만드는 최대 제곱 거리를 0.25로 제한한다.
            weights[column] = np.sqrt(0.25 / 2)
        transformers.append((column, pipeline, [column]))
    preprocessor = ColumnTransformer(transformers, transformer_weights=weights)
    matrix = preprocessor.fit_transform(frame)
    return preprocessor, matrix, {
        "features": selected, "excluded": excluded,
        "log1p": [column for column in selected if column in log_columns],
        "numeric": "중앙값 대체, RobustScaler",
        "categorical": "UNKNOWN 대체, 원-핫 인코딩, 변수별 불일치 제곱 거리 최대 0.25",
    }
