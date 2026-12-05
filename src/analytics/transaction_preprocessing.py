"""정보계 공통 분석 규격, 표준화, 검증 및 거래 집계."""

import numpy as np
import pandas as pd


COMMON_COLUMNS = [
    # 거래 식별 정보
    "transaction_key",
    "industry",
    "platform_id",
    "merchant_id",

    # 결제 및 취소 정보
    "payment_amount",
    "cancel_amount",
    "payment_status",

    # 날짜 및 시간 정보
    "payment_at",
    "payment_date",
    "canceled_at",
    "service_completed_at",

    # 결제수단 및 카드 정보
    "payment_method",
    "card_issuer",
    "card_acquirer",
    "card_type",
    "card_owner_type",
    "installment_months",
    "is_interest_free",
    "interest_payer",
    "card_amount_krw",
    "use_card_point",

    # 간편결제 정보
    "easy_pay_provider",
    "easy_pay_funding_type",
    "easy_pay_amount_krw",
    "easy_pay_discount_amount_krw"
]


TEXT_COLUMNS = [
    "transaction_key",
    "industry",
    "platform_id",
    "merchant_id",
    "payment_status",
    "payment_method",
    "card_issuer",
    "card_acquirer",
    "card_type",
    "card_owner_type",
    "interest_payer",
    "easy_pay_provider",
    "easy_pay_funding_type"
]


INTEGER_COLUMNS = [
    "payment_amount",
    "cancel_amount",
    "installment_months",
    "card_amount_krw",
    "easy_pay_amount_krw",
    "easy_pay_discount_amount_krw"
]


BOOLEAN_COLUMNS = [
    "is_interest_free",
    "use_card_point"
]


DATETIME_COLUMNS = [
    "payment_at",
    "canceled_at",
    "service_completed_at"
]


def standardize_transactions(frame, source_timezone):

    result = frame[COMMON_COLUMNS].copy()

    # 문자열 표준화
    for col in TEXT_COLUMNS:
        result[col] = (
            result[col]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
        )

    # 정수형 표준화: 결측값 허용
    for col in INTEGER_COLUMNS:
        result[col] = pd.to_numeric(
            result[col],
            errors="raise"
        ).astype("Int64")

    # Boolean 표준화: CSV 및 MySQL 표현 지원
    boolean_mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "1.0": True,
        "0.0": False
    }

    for col in BOOLEAN_COLUMNS:

        values = (
            result[col]
            .astype("string")
            .str.strip()
            .str.lower()
        )

        invalid = (
            values.notna()
            & ~values.isin(boolean_mapping)
        )

        if invalid.any():
            raise ValueError(f"{col}: 잘못된 Boolean 값")

        result[col] = (
            values.map(boolean_mapping)
            .astype("boolean")
        )

    # 시각 데이터를 한국시간 기준으로 통일
    for col in DATETIME_COLUMNS:

        timestamps = pd.to_datetime(
            result[col],
            errors="raise"
        )

        if timestamps.dt.tz is None:
            timestamps = timestamps.dt.tz_localize(
                source_timezone
            )

        result[col] = (
            timestamps.dt.tz_convert("Asia/Seoul")
            .dt.tz_localize(None)
        )

    # 결제일 표준화
    result["payment_date"] = pd.to_datetime(
        result["payment_date"],
        errors="raise"
    ).dt.normalize()

    return result


def validate_transactions(frame):

    if list(frame.columns) != COMMON_COLUMNS:
        raise ValueError("공통 분석 컬럼 규격 불일치")

    required_columns = [
        "transaction_key",
        "platform_id",
        "payment_amount",
        "cancel_amount",
        "payment_status",
        "payment_at",
        "payment_date"
    ]

    canceled = frame["payment_status"].eq(
        "CANCELED"
    ).fillna(False)

    approved = frame["payment_status"].eq(
        "APPROVED"
    ).fillna(False)

    checks = {
        "공통 컬럼 규격": (
            list(frame.columns) == COMMON_COLUMNS
        ),

        "필수 컬럼 결측 없음": (
            not frame[required_columns].isna().any().any()
        ),

        "거래 식별자 중복 없음": (
            frame["transaction_key"].is_unique
        ),

        "결제금액 양수": (
            frame["payment_amount"].gt(0)
            .fillna(False).all()
        ),

        "취소금액 유효 범위": (
            frame["cancel_amount"].ge(0)
            & frame["cancel_amount"].le(frame["payment_amount"])
        ).fillna(False).all(),

        "결제 상태 유효성": (
            frame["payment_status"]
            .isin(["APPROVED", "CANCELED"])
            .all()
        ),

        "정상 결제 취소금액 0원": (
            frame.loc[approved, "cancel_amount"]
            .eq(0).fillna(False).all()
        ),

        "취소 결제 전액 취소": (
            frame.loc[canceled, "cancel_amount"]
            .eq(frame.loc[canceled, "payment_amount"])
            .fillna(False).all()
        ),

        "취소 거래 취소일 존재": (
            frame.loc[canceled, "canceled_at"].notna().all()
        ),

        "정상 거래 취소일 없음": (
            frame.loc[approved, "canceled_at"].isna().all()
        ),

        "결제일과 결제시각 일치": (
            frame["payment_at"].dt.normalize()
            .eq(frame["payment_date"])
            .all()
        ),

        "결제 이후 취소": (
            frame["canceled_at"].isna()
            | frame["canceled_at"].ge(frame["payment_at"])
        ).all(),

        "결제 이후 서비스 완료": (
            frame["service_completed_at"].isna()
            | frame["service_completed_at"].ge(frame["payment_at"])
        ).all()
    }

    validation_result = pd.DataFrame([
        {
            "검증 항목": name,
            "결과": "PASS" if passed else "FAIL"
        }
        for name, passed in checks.items()
    ])

    failed = [
        name for name, passed in checks.items()
        if not passed
    ]

    if failed:
        raise ValueError(f"정합성 검증 실패: {failed}")

    return validation_result


def snapshot_transactions(frame, as_of):

    cutoff = pd.Timestamp(as_of)

    result = frame.loc[
        frame["payment_at"].lt(cutoff)
    ].copy()

    known_cancel = (
        result["canceled_at"].notna()
        & result["canceled_at"].lt(cutoff)
    )

    known_completion = (
        result["service_completed_at"].notna()
        & result["service_completed_at"].lt(cutoff)
    )

    # 분석 시점 이후 발생한 취소 정보 제거
    result.loc[~known_cancel, "canceled_at"] = pd.NaT
    result.loc[~known_cancel, "cancel_amount"] = 0

    result["payment_status"] = pd.Series(
        np.where(
            known_cancel,
            "CANCELED",
            "APPROVED"
        ),
        index=result.index,
        dtype="string"
    )

    # 분석 시점 이후 서비스 완료 정보 제거
    result.loc[
        ~known_completion, "service_completed_at"
    ] = pd.NaT

    return result


PERIOD_FREQUENCIES = {
    "daily": "D",
    "weekly": "W-SUN",
    "monthly": "M"
}


GROUP_COLUMNS = [
    "industry",
    "platform_id",
    "merchant_id"
]


def aggregate_transactions(
    frame,
    start_date,
    end_date,
    period="daily",
    group_cols=None
):

    if period not in PERIOD_FREQUENCIES:
        raise ValueError(f"지원하지 않는 집계 주기: {period}")

    group_cols = list(group_cols or [])

    if not set(group_cols).issubset(GROUP_COLUMNS):
        raise ValueError("지원하지 않는 집계 기준")

    start = pd.Timestamp(start_date).normalize()

    end = (
        pd.Timestamp(end_date).normalize()
        + pd.Timedelta(days=1)
    )

    if start >= end:
        raise ValueError("조회 기간이 올바르지 않습니다.")

    freq = PERIOD_FREQUENCIES[period]

    # 조회 종료일까지 확인 가능한 거래 정보만 사용
    data = snapshot_transactions(frame, as_of=end)

    # 결제 승인일 기준 집계
    payments = data.loc[
        data["payment_at"].ge(start)
        & data["payment_at"].lt(end),
        group_cols + ["payment_at", "payment_amount"]
    ].copy()

    payments["period_date"] = (
        payments["payment_at"]
        .dt.to_period(freq)
        .dt.start_time
    )

    keys = ["period_date"] + group_cols

    payment_summary = (
        payments.groupby(keys, dropna=False)
        .agg(
            gross_sales=("payment_amount", "sum"),
            transaction_count=("payment_amount", "size")
        )
        .reset_index()
    )

    # 실제 취소 발생일 기준 집계
    cancellations = data.loc[
        data["canceled_at"].ge(start)
        & data["canceled_at"].lt(end),
        group_cols + ["canceled_at", "cancel_amount"]
    ].copy()

    cancellations["period_date"] = (
        cancellations["canceled_at"]
        .dt.to_period(freq)
        .dt.start_time
    )

    cancel_summary = (
        cancellations.groupby(keys, dropna=False)
        .agg(
            cancel_sales=("cancel_amount", "sum"),
            cancel_count=("cancel_amount", "size")
        )
        .reset_index()
    )

    # 결제와 취소 집계 결과 결합
    result = payment_summary.merge(
        cancel_summary,
        on=keys,
        how="outer"
    )

    metric_columns = [
        "gross_sales",
        "transaction_count",
        "cancel_sales",
        "cancel_count"
    ]

    for col in metric_columns:
        result[col] = (
            result[col].fillna(0).astype("Int64")
        )

    # 공통 파생변수
    result["net_sales"] = (
        result["gross_sales"]
        - result["cancel_sales"]
    )

    result["avg_payment_amount"] = (
        result["gross_sales"]
        / result["transaction_count"].replace(0, pd.NA)
    )

    return (
        result.sort_values(keys)
        .reset_index(drop=True)
    )
