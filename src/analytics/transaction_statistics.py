"""공통 결제 통계 분석 함수. 표준화된 거래 DataFrame을 입력받아 집계 결과를 반환한다.

데이터 로딩, 시각화, API 및 화면 구성과 독립적으로 사용한다.
"""

import numpy as np
import pandas as pd

from . import transaction_preprocessing as prep


def filter_transactions(
    frame,
    industry=None,
    platform_id=None,
    merchant_id=None
):

    conditions = {
        "industry": industry,
        "platform_id": platform_id,
        "merchant_id": merchant_id
    }

    mask = pd.Series(True, index=frame.index)

    for column, value in conditions.items():

        if value is None:
            continue

        if isinstance(value, str):
            value = [value]

        mask &= frame[column].isin(value)

    return frame.loc[mask]


def get_comparison_period(start_date, end_date):

    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()

    if start > end:
        raise ValueError("조회 시작일과 종료일을 확인하세요.")

    days = (end - start).days + 1

    previous_end = start - pd.Timedelta(days=1)

    previous_start = (
        previous_end - pd.Timedelta(days=days - 1)
    )

    return previous_start, previous_end


def calculate_kpi(
    frame,
    start_date,
    end_date,
    industry=None,
    platform_id=None,
    merchant_id=None
):

    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()

    if start > end:
        raise ValueError("잘못된 조회 기간")

    filtered = filter_transactions(
        frame,
        industry=industry,
        platform_id=platform_id,
        merchant_id=merchant_id
    )

    summary = prep.aggregate_transactions(
        filtered,
        start_date=start,
        end_date=end,
        period="daily"
    )

    gross_sales = int(summary["gross_sales"].sum())
    transaction_count = int(summary["transaction_count"].sum())
    cancel_sales = int(summary["cancel_sales"].sum())
    cancel_count = int(summary["cancel_count"].sum())

    # 조회 기간 중 결제가 발생한 거래
    payments = filtered.loc[
        filtered["payment_date"].between(start, end)
    ]

    # 결제가 발생한 플랫폼 수
    active_platforms = payments["platform_id"].nunique()

    # 플랫폼과 입점사 조합으로 활성 입점사 식별
    active_merchants = len(
        payments[["platform_id", "merchant_id"]]
        .dropna()
        .drop_duplicates()
    )

    return {
        "gross_sales": gross_sales,
        "transaction_count": transaction_count,
        "cancel_sales": cancel_sales,
        "cancel_count": cancel_count,
        "net_sales": gross_sales - cancel_sales,
        "avg_payment_amount": (
            gross_sales / transaction_count
            if transaction_count > 0
            else np.nan
        ),
        "active_platforms": int(active_platforms),
        "active_merchants": int(active_merchants)
    }


KPI_NAMES = {
    "gross_sales": "총결제금액",
    "transaction_count": "총결제건수",
    "cancel_sales": "총취소금액",
    "cancel_count": "총취소건수",
    "net_sales": "순결제금액",
    "avg_payment_amount": "평균 결제금액",
    "active_platforms": "활성 플랫폼 수",
    "active_merchants": "활성 입점사 수"
}


def calculate_growth_rate(current, previous):

    if pd.isna(current) or pd.isna(previous):
        return np.nan

    if previous <= 0:
        return np.nan

    return (
        (current - previous)
        / previous * 100
    )


def compare_kpi(
    frame,
    start_date,
    end_date,
    industry=None,
    platform_id=None,
    merchant_id=None,
    coverage_start=None,
    coverage_end=None
):

    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()

    previous_start, previous_end = get_comparison_period(
        start, end
    )

    # 데이터 보유 범위 밖의 기간을 0건으로 오인하지 않도록 처리
    def is_covered(period_start, period_end):

        if coverage_start is not None:
            if period_start < pd.Timestamp(coverage_start):
                return False

        if coverage_end is not None:
            if period_end > pd.Timestamp(coverage_end):
                return False

        return True

    filters = {
        "industry": industry,
        "platform_id": platform_id,
        "merchant_id": merchant_id
    }

    current = (
        calculate_kpi(frame, start, end, **filters)
        if is_covered(start, end)
        else {key: np.nan for key in KPI_NAMES}
    )

    previous = (
        calculate_kpi(
            frame,
            previous_start,
            previous_end,
            **filters
        )
        if is_covered(previous_start, previous_end)
        else {key: np.nan for key in KPI_NAMES}
    )

    return pd.DataFrame([
        {
            "metric": key,
            "current": current[key],
            "previous": previous[key],
            "difference": current[key] - previous[key],
            "growth_rate": calculate_growth_rate(
                current[key],
                previous[key]
            )
        }
        for key in KPI_NAMES
    ])


TREND_FREQUENCIES = {
    "daily": "D",
    "weekly": "W-SUN",
    "monthly": "M",
    "quarterly": "Q-DEC"
}


ADDITIVE_METRICS = [
    "gross_sales",
    "transaction_count",
    "cancel_sales",
    "cancel_count"
]


def calculate_trend(
    frame,
    start_date,
    end_date,
    period="daily",
    industry=None,
    platform_id=None,
    merchant_id=None
):

    if period not in TREND_FREQUENCIES:
        raise ValueError("지원하지 않는 집계 주기")

    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()

    if start > end:
        raise ValueError("잘못된 조회 기간")

    filtered = filter_transactions(
        frame,
        industry=industry,
        platform_id=platform_id,
        merchant_id=merchant_id
    )

    # 분기별 집계는 기존 월별 집계 함수 재사용
    base_period = (
        "monthly" if period == "quarterly" else period
    )

    result = prep.aggregate_transactions(
        filtered,
        start_date=start,
        end_date=end,
        period=base_period
    )

    freq = TREND_FREQUENCIES[period]

    if period == "quarterly":

        result["period_date"] = (
            result["period_date"]
            .dt.to_period(freq)
            .dt.start_time
        )

        result = (
            result.groupby("period_date")[ADDITIVE_METRICS]
            .sum()
            .reset_index()
        )

    # 거래가 발생하지 않은 기간도 포함
    period_index = pd.period_range(
        start=start,
        end=end,
        freq=freq
    ).start_time

    result = (
        result.set_index("period_date")
        [ADDITIVE_METRICS]
        .reindex(period_index)
        .fillna(0)
    )

    result.index.name = "period_date"

    result = result.reset_index()

    for col in ADDITIVE_METRICS:
        result[col] = result[col].astype("Int64")

    # 합계 기준 파생변수 재계산
    result["net_sales"] = (
        result["gross_sales"] - result["cancel_sales"]
    )

    result["avg_payment_amount"] = (
        result["gross_sales"]
        / result["transaction_count"].replace(0, pd.NA)
    )

    return result


def calculate_group_statistics(
    frame,
    start_date,
    end_date,
    group_cols,
    industry=None,
    platform_id=None,
    merchant_id=None,
    coverage_start=None,
    coverage_end=None
):

    group_cols = list(group_cols)

    allowed_columns = {
        "industry",
        "platform_id",
        "merchant_id"
    }

    if not group_cols or not set(group_cols).issubset(allowed_columns):
        raise ValueError("잘못된 분석 기준")

    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()

    previous_start, previous_end = get_comparison_period(
        start, end
    )

    def is_covered(s, e):

        return (
            (coverage_start is None or s >= pd.Timestamp(coverage_start))
            and
            (coverage_end is None or e <= pd.Timestamp(coverage_end))
        )

    if not is_covered(start, end):
        raise ValueError("조회 기간이 데이터 보유 범위를 벗어났습니다.")

    filtered = filter_transactions(
        frame,
        industry=industry,
        platform_id=platform_id,
        merchant_id=merchant_id
    )

    # 동일한 집계 함수로 현재 및 직전 기간 계산
    def summarize(s, e):

        summary = prep.aggregate_transactions(
            filtered,
            start_date=s,
            end_date=e,
            period="monthly",
            group_cols=group_cols
        )

        return (
            summary.groupby(
                group_cols,
                dropna=False,
                as_index=False
            )[ADDITIVE_METRICS]
            .sum()
        )

    current = summarize(start, end)

    previous_available = is_covered(
        previous_start, previous_end
    )

    if previous_available:

        previous = summarize(
            previous_start,
            previous_end
        )

        previous = previous.rename(columns={
            col: f"previous_{col}"
            for col in ADDITIVE_METRICS
        })

        result = current.merge(
            previous,
            on=group_cols,
            how="outer"
        )

        for col in ADDITIVE_METRICS:

            result[f"previous_{col}"] = (
                result[f"previous_{col}"]
                .fillna(0)
                .astype("Int64")
            )

    else:

        result = current.copy()

        for col in ADDITIVE_METRICS:
            result[f"previous_{col}"] = pd.NA

    # 거래가 없었던 집단은 0으로 처리
    for col in ADDITIVE_METRICS:
        result[col] = result[col].fillna(0).astype("Int64")

    result["net_sales"] = (
        result["gross_sales"] - result["cancel_sales"]
    )

    result["avg_payment_amount"] = (
        result["gross_sales"]
        / result["transaction_count"].replace(0, pd.NA)
    )

    # 조회 대상 전체에서 차지하는 결제금액 비중
    total_sales = result["gross_sales"].sum()

    result["gross_sales_share"] = (
        result["gross_sales"] / total_sales * 100
        if total_sales > 0
        else np.nan
    )

    # 거래금액 및 거래건수 증감률
    for col in ["gross_sales", "transaction_count"]:

        result[f"{col}_growth"] = [
            calculate_growth_rate(current, previous)
            for current, previous in zip(
                result[col],
                result[f"previous_{col}"]
            )
        ]

    return (
        result.sort_values(
            "gross_sales",
            ascending=False
        )
        .reset_index(drop=True)
    )


def calculate_industry_statistics(
    frame,
    start_date,
    end_date,
    **kwargs
):

    return calculate_group_statistics(
        frame,
        start_date,
        end_date,
        group_cols=["industry"],
        **kwargs
    )


def calculate_platform_statistics(
    frame,
    start_date,
    end_date,
    **kwargs
):

    return calculate_group_statistics(
        frame,
        start_date,
        end_date,
        group_cols=["industry", "platform_id"],
        **kwargs
    )


def calculate_platform_concentration(platform_statistics):

    total_sales = platform_statistics["gross_sales"].sum()

    sorted_sales = (
        platform_statistics["gross_sales"]
        .sort_values(ascending=False)
    )

    return {
        "top1_share": (
            sorted_sales.head(1).sum() / total_sales * 100
            if total_sales > 0 else np.nan
        ),
        "top3_share": (
            sorted_sales.head(3).sum() / total_sales * 100
            if total_sales > 0 else np.nan
        ),
        "top5_share": (
            sorted_sales.head(5).sum() / total_sales * 100
            if total_sales > 0 else np.nan
        )
    }


def calculate_merchant_statistics(
    frame,
    start_date,
    end_date,
    platform_id,
    **kwargs
):

    if not platform_id or not isinstance(platform_id, str):
        raise ValueError("조회할 플랫폼 ID가 필요합니다.")

    return calculate_group_statistics(
        frame,
        start_date,
        end_date,
        group_cols=[
            "industry",
            "platform_id",
            "merchant_id"
        ],
        platform_id=platform_id,
        **kwargs
    )


def select_payment_cohort(
    frame,
    start_date,
    end_date,
    as_of,
    industry=None,
    platform_id=None,
    merchant_id=None
):

    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()
    cutoff = pd.Timestamp(as_of)

    if start > end:
        raise ValueError("잘못된 조회 기간")

    if end + pd.Timedelta(days=1) > cutoff:
        raise ValueError("조회 기간이 분석 기준 시점을 초과합니다.")

    filtered = filter_transactions(
        frame,
        industry=industry,
        platform_id=platform_id,
        merchant_id=merchant_id
    )

    # 분석 기간에 결제된 거래만 선택
    cohort = filtered.loc[
        filtered["payment_date"].between(start, end)
        & filtered["payment_at"].lt(cutoff)
    ].copy()

    return cohort


def calculate_cancellation_statistics(
    frame,
    start_date,
    end_date,
    as_of,
    observation_days=14,
    group_cols=None,
    industry=None,
    platform_id=None,
    merchant_id=None
):

    if not isinstance(observation_days, int) or observation_days <= 0:
        raise ValueError("관측 기간은 양의 정수여야 합니다.")

    group_cols = list(group_cols or [])

    if not set(group_cols).issubset({
        "industry", "platform_id", "merchant_id"
    }):
        raise ValueError("잘못된 분석 기준")

    cutoff = pd.Timestamp(as_of)

    cohort = select_payment_cohort(
        frame,
        start_date,
        end_date,
        as_of,
        industry=industry,
        platform_id=platform_id,
        merchant_id=merchant_id
    )

    # 거래별 관측 종료 시점
    observation_end = (
        cohort["payment_at"]
        + pd.Timedelta(days=observation_days)
    )

    # 관측 기간을 충분히 확보한 거래
    eligible = observation_end.le(cutoff)

    # 관측 기간 내 실제 취소된 거래
    canceled = (
        eligible
        & cohort["canceled_at"].notna()
        & cohort["canceled_at"].ge(cohort["payment_at"])
        & cohort["canceled_at"].lt(observation_end)
        & cohort["canceled_at"].lt(cutoff)
        & cohort["cancel_amount"].gt(0)
    ).fillna(False)

    cohort["payment_count"] = 1

    cohort["eligible_count"] = eligible.astype(int)

    cohort["eligible_sales"] = (
        cohort["payment_amount"].where(eligible, 0)
    )

    cohort["canceled_count"] = canceled.astype(int)

    cohort["canceled_sales"] = (
        cohort["cancel_amount"].where(canceled, 0)
    )

    cohort["cancel_elapsed_days"] = (
        (
            cohort["canceled_at"]
            - cohort["payment_at"]
        ).dt.total_seconds() / 86400
    ).where(canceled)

    aggregations = {
        "payment_count": "sum",
        "eligible_count": "sum",
        "eligible_sales": "sum",
        "canceled_count": "sum",
        "canceled_sales": "sum",
        "cancel_elapsed_days": "mean"
    }

    if group_cols:

        result = (
            cohort.groupby(group_cols, dropna=False)
            .agg(aggregations)
            .reset_index()
        )

    else:

        result = pd.DataFrame([{
            col: cohort[col].agg(method)
            for col, method in aggregations.items()
        }])

    result["excluded_count"] = (
        result["payment_count"]
        - result["eligible_count"]
    )

    # 결제건수 기준 취소율
    result["cancel_count_rate"] = (
        result["canceled_count"]
        / result["eligible_count"].replace(0, np.nan)
        * 100
    )

    # 결제금액 기준 취소율
    result["cancel_amount_rate"] = (
        result["canceled_sales"]
        / result["eligible_sales"].replace(0, np.nan)
        * 100
    )

    result["observation_days"] = observation_days

    return result


def calculate_service_statistics(
    frame,
    start_date,
    end_date,
    as_of,
    group_cols=None,
    industry=None,
    platform_id=None,
    merchant_id=None
):

    group_cols = list(group_cols or [])

    if not set(group_cols).issubset({
        "industry", "platform_id", "merchant_id"
    }):
        raise ValueError("잘못된 분석 기준")

    cutoff = pd.Timestamp(as_of)

    cohort = select_payment_cohort(
        frame,
        start_date,
        end_date,
        as_of,
        industry=industry,
        platform_id=platform_id,
        merchant_id=merchant_id
    )

    # 기준 시점에 확인된 취소 거래
    canceled = (
        cohort["canceled_at"].notna()
        & cohort["canceled_at"].lt(cutoff)
        & cohort["cancel_amount"].gt(0)
    ).fillna(False)

    # 취소가 확인되지 않은 거래
    valid = ~canceled

    # 기준 시점에 서비스 완료가 확인된 거래
    completed = (
        valid
        & cohort["service_completed_at"].notna()
        & cohort["service_completed_at"].lt(cutoff)
        & cohort["service_completed_at"].ge(
            cohort["payment_at"]
        )
    ).fillna(False)

    cohort["payment_count"] = 1

    cohort["canceled_count"] = canceled.astype(int)

    cohort["valid_count"] = valid.astype(int)

    cohort["completed_count"] = completed.astype(int)

    cohort["unconfirmed_count"] = (
        valid & ~completed
    ).astype(int)

    cohort["completion_elapsed_days"] = (
        (
            cohort["service_completed_at"]
            - cohort["payment_at"]
        ).dt.total_seconds() / 86400
    ).where(completed)

    aggregations = {
        "payment_count": "sum",
        "canceled_count": "sum",
        "valid_count": "sum",
        "completed_count": "sum",
        "unconfirmed_count": "sum",
        "completion_elapsed_days": "mean"
    }

    if group_cols:

        result = (
            cohort.groupby(group_cols, dropna=False)
            .agg(aggregations)
            .reset_index()
        )

    else:

        result = pd.DataFrame([{
            col: cohort[col].agg(method)
            for col, method in aggregations.items()
        }])

    result["completion_rate"] = (
        result["completed_count"]
        / result["valid_count"].replace(0, np.nan)
        * 100
    )

    return result


def summarize_payment_dimension(frame, dimension, amount_col):

    data = frame[[dimension, amount_col]].copy()

    data[dimension] = (
        data[dimension]
        .astype("string")
        .fillna("UNKNOWN")
    )

    result = (
        data.groupby(dimension, dropna=False)
        .agg(
            payment_amount=(amount_col, "sum"),
            transaction_count=(amount_col, "size")
        )
        .reset_index()
    )

    total_amount = result["payment_amount"].sum()
    total_count = result["transaction_count"].sum()

    result["amount_share"] = (
        result["payment_amount"] / total_amount * 100
        if total_amount > 0 else np.nan
    )

    result["count_share"] = (
        result["transaction_count"] / total_count * 100
        if total_count > 0 else np.nan
    )

    result["avg_payment_amount"] = (
        result["payment_amount"]
        / result["transaction_count"].replace(0, np.nan)
    )

    return (
        result.sort_values(
            "payment_amount",
            ascending=False
        )
        .reset_index(drop=True)
    )


CARD_DIMENSIONS = {
    "card_issuer",
    "card_acquirer",
    "card_type",
    "card_owner_type",
    "installment_type",
    "installment_months",
    "is_interest_free",
    "interest_payer",
    "use_card_point"
}


def calculate_card_statistics(
    frame,
    start_date,
    end_date,
    dimension="card_issuer",
    industry=None,
    platform_id=None,
    merchant_id=None
):

    if dimension not in CARD_DIMENSIONS:
        raise ValueError("지원하지 않는 카드 분석 기준")

    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()

    if start > end:
        raise ValueError("잘못된 조회 기간")

    filtered = filter_transactions(
        frame,
        industry=industry,
        platform_id=platform_id,
        merchant_id=merchant_id
    )

    # 일반 카드 및 카드 기반 간편결제 포함
    cards = filtered.loc[
        filtered["payment_date"].between(start, end)
        & filtered["card_amount_krw"].gt(0)
    ].copy()

    # 일시불 및 할부 구분
    cards["installment_type"] = "UNKNOWN"

    cards.loc[
        cards["installment_months"].eq(0),
        "installment_type"
    ] = "LUMP_SUM"

    cards.loc[
        cards["installment_months"].ge(2),
        "installment_type"
    ] = "INSTALLMENT"

    # 할부 상세 분석은 할부 거래만 대상으로 집계
    if dimension in {
        "installment_months",
        "is_interest_free",
        "interest_payer"
    }:

        cards = cards.loc[
            cards["installment_months"].ge(2)
        ]

    return summarize_payment_dimension(
        cards,
        dimension=dimension,
        amount_col="card_amount_krw"
    )


def calculate_woori_card_statistics(
    frame,
    start_date,
    end_date,
    industry=None,
    platform_id=None,
    merchant_id=None
):

    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()

    if start > end:
        raise ValueError("잘못된 조회 기간")

    filtered = filter_transactions(
        frame,
        industry=industry,
        platform_id=platform_id,
        merchant_id=merchant_id
    )

    cards = filtered.loc[
        filtered["payment_date"].between(start, end)
        & filtered["card_amount_krw"].gt(0)
    ].copy()

    is_woori = cards["card_issuer"].eq("WOORI").fillna(False)

    cards["woori_amount"] = (
        cards["card_amount_krw"].where(is_woori, 0)
    )

    cards["woori_count"] = is_woori.astype(int)

    result = (
        cards.groupby("industry", dropna=False)
        .agg(
            total_card_amount=("card_amount_krw", "sum"),
            total_card_count=("transaction_key", "size"),
            woori_amount=("woori_amount", "sum"),
            woori_count=("woori_count", "sum")
        )
        .reset_index()
    )

    result["woori_amount_share"] = (
        result["woori_amount"]
        / result["total_card_amount"].replace(0, np.nan)
        * 100
    )

    result["woori_count_share"] = (
        result["woori_count"]
        / result["total_card_count"].replace(0, np.nan)
        * 100
    )

    return result


EASY_PAY_DIMENSIONS = {
    "payment_method",
    "easy_pay_provider",
    "easy_pay_funding_type"
}


def calculate_easy_pay_statistics(
    frame,
    start_date,
    end_date,
    dimension="easy_pay_provider",
    industry=None,
    platform_id=None,
    merchant_id=None
):

    if dimension not in EASY_PAY_DIMENSIONS:
        raise ValueError("지원하지 않는 간편결제 분석 기준")

    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()

    if start > end:
        raise ValueError("잘못된 조회 기간")

    filtered = filter_transactions(
        frame,
        industry=industry,
        platform_id=platform_id,
        merchant_id=merchant_id
    )

    payments = filtered.loc[
        filtered["payment_date"].between(start, end)
    ].copy()

    # 일반 카드와 간편결제 비교는 전체 거래 기준
    # 간편결제 서비스 및 재원 비교는 간편결제 거래만 사용
    if dimension != "payment_method":

        payments = payments.loc[
            payments["payment_method"].eq("EASY_PAY")
        ]

    return summarize_payment_dimension(
        payments,
        dimension=dimension,
        amount_col="payment_amount"
    )


def calculate_easy_pay_trend(
    frame,
    start_date,
    end_date,
    period="monthly",
    industry=None,
    platform_id=None,
    merchant_id=None
):

    if period not in TREND_FREQUENCIES:
        raise ValueError("지원하지 않는 집계 주기")

    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()

    if start > end:
        raise ValueError("잘못된 조회 기간")

    filtered = filter_transactions(
        frame,
        industry=industry,
        platform_id=platform_id,
        merchant_id=merchant_id
    )

    payments = filtered.loc[
        filtered["payment_date"].between(start, end)
    ].copy()

    payments["period_date"] = (
        payments["payment_date"]
        .dt.to_period(TREND_FREQUENCIES[period])
        .dt.start_time
    )

    is_easy_pay = (
        payments["payment_method"]
        .eq("EASY_PAY")
        .fillna(False)
    )

    payments["easy_pay_count"] = is_easy_pay.astype(int)

    payments["easy_pay_sales"] = (
        payments["payment_amount"].where(is_easy_pay, 0)
    )

    result = (
        payments.groupby("period_date")
        .agg(
            total_amount=("payment_amount", "sum"),
            total_count=("transaction_key", "size"),
            easy_pay_amount=("easy_pay_sales", "sum"),
            easy_pay_count=("easy_pay_count", "sum")
        )
    )

    period_index = pd.period_range(
        start=start,
        end=end,
        freq=TREND_FREQUENCIES[period]
    ).start_time

    result = result.reindex(period_index, fill_value=0)

    result.index.name = "period_date"

    result = result.reset_index()

    result["easy_pay_amount_share"] = (
        result["easy_pay_amount"]
        / result["total_amount"].replace(0, np.nan)
        * 100
    )

    result["easy_pay_count_share"] = (
        result["easy_pay_count"]
        / result["total_count"].replace(0, np.nan)
        * 100
    )

    return result


PATTERN_DIMENSIONS = {
    "weekday",
    "hour",
    "day_type"
}


def calculate_payment_pattern(
    frame,
    start_date,
    end_date,
    dimension="weekday",
    holiday_dates=None,
    industry=None,
    platform_id=None,
    merchant_id=None,
    coverage_start=None,
    coverage_end=None
):

    if dimension not in PATTERN_DIMENSIONS:
        raise ValueError("지원하지 않는 분석 기준")

    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()

    if start > end:
        raise ValueError("잘못된 조회 기간")

    if coverage_start is not None:
        if start < pd.Timestamp(coverage_start):
            raise ValueError("데이터 보유 범위 초과")

    if coverage_end is not None:
        if end > pd.Timestamp(coverage_end):
            raise ValueError("데이터 보유 범위 초과")

    filtered = filter_transactions(
        frame,
        industry=industry,
        platform_id=platform_id,
        merchant_id=merchant_id
    )

    payments = filtered.loc[
        filtered["payment_date"].between(start, end)
    ].copy()

    # 거래가 없는 날짜까지 포함한 전체 달력
    calendar = pd.date_range(start, end, freq="D")

    if dimension == "weekday":

        payments["weekday"] = (
            payments["payment_date"].dt.dayofweek
        )

        categories = list(range(7))

        day_counts = (
            pd.Series(calendar.dayofweek)
            .value_counts()
            .reindex(categories, fill_value=0)
        )

    elif dimension == "hour":

        payments["hour"] = (
            payments["payment_at"].dt.hour
        )

        categories = list(range(24))

        day_counts = pd.Series(
            len(calendar),
            index=categories
        )

    else:

        if holiday_dates is None:
            raise ValueError("공휴일 데이터가 필요합니다.")

        holidays = pd.DatetimeIndex(
            pd.to_datetime(holiday_dates)
        ).normalize()

        # 공휴일 우선 분류: 평일·주말과 중복되지 않도록 처리
        def classify_day(dates):

            dates = pd.DatetimeIndex(dates)

            return np.select(
                [
                    dates.isin(holidays),
                    dates.dayofweek >= 5
                ],
                [
                    "HOLIDAY",
                    "WEEKEND"
                ],
                default="WEEKDAY"
            )

        payments["day_type"] = classify_day(
            payments["payment_date"]
        )

        categories = [
            "WEEKDAY",
            "WEEKEND",
            "HOLIDAY"
        ]

        day_counts = (
            pd.Series(classify_day(calendar))
            .value_counts()
            .reindex(categories, fill_value=0)
        )

    result = (
        payments.groupby(dimension)
        .agg(
            gross_sales=("payment_amount", "sum"),
            transaction_count=("transaction_key", "size")
        )
        .reindex(categories, fill_value=0)
    )

    result["day_count"] = day_counts

    result.index.name = dimension

    result = result.reset_index()

    # 해당 요일 또는 날짜 유형의 일평균 통계
    result["daily_avg_sales"] = (
        result["gross_sales"]
        / result["day_count"].replace(0, np.nan)
    )

    result["daily_avg_count"] = (
        result["transaction_count"]
        / result["day_count"].replace(0, np.nan)
    )

    result["avg_payment_amount"] = (
        result["gross_sales"]
        / result["transaction_count"].replace(0, np.nan)
    )

    total_sales = result["gross_sales"].sum()
    total_count = result["transaction_count"].sum()

    result["amount_share"] = (
        result["gross_sales"] / total_sales * 100
        if total_sales > 0 else np.nan
    )

    result["count_share"] = (
        result["transaction_count"] / total_count * 100
        if total_count > 0 else np.nan
    )

    return result
