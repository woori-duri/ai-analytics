# 플랫폼 복합 이상징후 탐지 서비스 모듈
# 담당자: 최윤하 | 날짜: 2026-12-10 | 기능: 할부 개월 수가 누락된 거래를 미확인으로 처리해 이상징후 집계를 계속한다.
import numpy as np
import pandas as pd
import joblib
import sklearn

GROUP_COLUMNS = ['industry', 'platform_id']
WINDOW_DAYS = 7
REFERENCE_DAYS = 28
MIN_REFERENCE_DAYS = 7
CANCEL_OBSERVATION_DAYS = 14
MIN_CANCEL_COUNT = 5
PAYMENT_FEATURES = ['count_log_ratio', 'sales_log_ratio', 'amount_log_ratio', 'count_z', 'sales_z', 'amount_z', 'zero_transactions', 'amount_available', 'log_reference_daily_count', 'reference_days', 'active_merchant_log_ratio', 'merchant_hhi_delta', 'merchant_data_coverage', 'merchant_hhi_available', 'active_merchants_available', 'easy_pay_share', 'easy_pay_share_delta', 'easy_pay_data_coverage', 'installment_share', 'installment_share_delta', 'installment_data_coverage', 'credit_card_share', 'credit_card_share_delta', 'credit_card_data_coverage', 'holiday_share', 'holiday_share_delta']
CANCEL_FEATURES = ['current_cancel_rate', 'reference_cancel_rate', 'cancel_rate_delta', 'cancel_rate_log_ratio', 'cancel_z', 'reference_cancel_rate_std', 'count_log_ratio', 'log_current_count', 'log_reference_daily_count', 'reference_days', 'holiday_share', 'holiday_share_delta']

# 담당자: 최윤하 | 날짜: 2026-12-10 | 기능: 결제 특성별 집계에서 할부 정보가 없는 거래를 할부 건수에서 제외한다.
def build_anomaly_daily_panel(
    frame,
    coverage,
    data_cutoff
):

    cutoff = pd.Timestamp(data_cutoff)

    source = frame.copy()

    source["date"] = pd.to_datetime(
        source["payment_date"]
    ).dt.normalize()

    source = source.loc[
        source["payment_at"].lt(cutoff)
    ].copy()

    # 결제 후 14일 이내 취소 여부
    observation_end = (
        source["payment_at"]
        + pd.Timedelta(days=CANCEL_OBSERVATION_DAYS)
    )

    source["cancel_14d"] = (
        source["canceled_at"].notna()
        & source["canceled_at"].ge(source["payment_at"])
        & source["canceled_at"].lt(observation_end)
        & source["canceled_at"].lt(cutoff)
    ).astype(int)

    # 입점사 정보 존재 여부
    source["merchant_id"] = (
        source["merchant_id"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
    )

    source["merchant_known"] = (
        source["merchant_id"].notna()
    ).astype(int)

    # 결제수단 특성
    method = (
        source["payment_method"]
        .astype("string")
        .str.upper()
    )

    source["method_known"] = (
        method.isin(["CARD", "EASY_PAY"])
    ).astype(int)

    source["easy_pay_flag"] = (
        method.isin(["EASY_PAY"])
    ).astype(int)

    # 할부 특성
    installment = pd.to_numeric(
        source["installment_months"],
        errors="coerce"
    )

    source["installment_known"] = (
        installment.notna()
        & installment.ge(0)
    ).astype(int)

    source["installment_flag"] = (
        installment.gt(1).fillna(False)
    ).astype(int)

    # 신용·체크카드 특성
    card_type = (
        source["card_type"]
        .astype("string")
        .str.upper()
    )

    source["card_type_known"] = (
        card_type.isin(["CREDIT", "DEBIT"])
    ).astype(int)

    source["credit_card_flag"] = (
        card_type.isin(["CREDIT"])
    ).astype(int)

    assert not coverage.duplicated(
        GROUP_COLUMNS
    ).any()

    results = []

    for meta in coverage.to_dict("records"):

        industry = meta["industry"]
        platform_id = meta["platform_id"]

        start = pd.Timestamp(
            meta["start_date"]
        ).normalize()

        end = pd.Timestamp(
            meta["end_date"]
        ).normalize()

        if start > end:
            raise ValueError("잘못된 데이터 수집 기간")

        if end + pd.Timedelta(days=1) > cutoff:
            raise ValueError("집계 종료일의 관측 미완료")

        group = source.loc[
            source["industry"].eq(industry)
            & source["platform_id"].eq(platform_id)
            & source["date"].between(start, end)
        ]

        dates = pd.date_range(
            start, end, freq="D"
        )

        daily = (
            group.groupby("date")
            .agg(
                gross_sales=("payment_amount", "sum"),
                transaction_count=("transaction_key", "size"),
                cancel_count_14d=("cancel_14d", "sum"),

                merchant_known_count=("merchant_known", "sum"),

                method_known_count=("method_known", "sum"),
                easy_pay_count=("easy_pay_flag", "sum"),

                installment_known_count=("installment_known", "sum"),
                installment_count=("installment_flag", "sum"),

                card_type_known_count=("card_type_known", "sum"),
                credit_card_count=("credit_card_flag", "sum")
            )
            .reindex(dates, fill_value=0)
        )

        # 일별 입점사별 결제금액
        merchant_daily = (
            group.dropna(subset=["merchant_id"])
            .groupby(["date", "merchant_id"])["payment_amount"]
            .sum()
        )

        # 일별 거래 발생 입점사 수
        active_merchants = (
            merchant_daily.groupby(level=0)
            .size()
        )

        daily["active_merchants"] = (
            active_merchants.reindex(
                dates,
                fill_value=0
            ).astype(float)
        )

        # 거래는 있지만 입점사 정보가 없는 경우
        daily.loc[
            daily["transaction_count"].gt(0)
            & daily["merchant_known_count"].eq(0),
            "active_merchants"
        ] = np.nan

        # 입점사별 결제금액 비중 및 집중도
        merchant_total = (
            merchant_daily.groupby(level=0)
            .transform("sum")
            .replace(0, np.nan)
        )

        merchant_share = (
            merchant_daily / merchant_total
        )

        daily_hhi = (
            merchant_share.pow(2)
            .groupby(level=0)
            .sum(min_count=1)
        )

        daily["merchant_hhi"] = daily_hhi.reindex(
            dates
        )

        daily["avg_payment_amount"] = (
            daily["gross_sales"]
            / daily["transaction_count"].replace(0, np.nan)
        )

        daily.index.name = "date"
        daily = daily.reset_index()

        daily["industry"] = industry
        daily["platform_id"] = platform_id

        # 14일 취소 관측 완료 시점
        daily["cancel_available_at"] = (
            daily["date"]
            + pd.Timedelta(days=CANCEL_OBSERVATION_DAYS + 1)
        )

        daily["cancel_matured"] = (
            daily["cancel_available_at"].le(cutoff)
        )

        daily.loc[
            ~daily["cancel_matured"],
            "cancel_count_14d"
        ] = np.nan

        daily["cancel_rate_14d"] = (
            daily["cancel_count_14d"]
            / daily["transaction_count"].replace(0, np.nan)
        )

        results.append(daily)

    if not results:
        raise ValueError("집계 가능한 플랫폼 없음")

    return (
        pd.concat(results, ignore_index=True)
        .sort_values(GROUP_COLUMNS + ["date"])
        .reset_index(drop=True)
    )


def rolling_current(
    series,
    min_periods=WINDOW_DAYS
):

    return series.rolling(
        WINDOW_DAYS,
        min_periods=min_periods
    )


def rolling_reference(
    series,
    min_periods=MIN_REFERENCE_DAYS
):

    return series.shift(WINDOW_DAYS).rolling(
        REFERENCE_DAYS,
        min_periods=min_periods
    )


def safe_divide(numerator, denominator):

    return (
        numerator
        / denominator.replace(0, np.nan)
    )


def log_ratio(current, reference):

    smoothing = (
        reference.abs()
        .mul(0.05)
        .clip(lower=1)
    )

    return np.log(
        (current + smoothing)
        / (reference + smoothing)
    )


def add_calendar_features(out, group, holiday_dates):

    holidays = group["date"].isin(
        holiday_dates
    ).astype(float)

    out["holiday_share"] = (
        rolling_current(holidays).mean()
    )

    out["holiday_share_delta"] = (
        out["holiday_share"]
        - rolling_reference(holidays).mean()
    )

    out["reference_days"] = rolling_reference(
        pd.Series(1.0, index=group.index)
    ).sum()

    return out


def build_payment_anomaly_features(
    panel,
    holiday_dates
):

    results = []

    for (industry, platform_id), group in panel.groupby(
        GROUP_COLUMNS
    ):

        g = group.sort_values(
            "date"
        ).reset_index(drop=True)

        out = g[
            GROUP_COLUMNS + ["date"]
        ].copy()

        count = g["transaction_count"].astype(float)
        sales = g["gross_sales"].astype(float)
        amount = g["avg_payment_amount"]

        # 1. 거래 규모 특성

        current_count = rolling_current(count).sum()
        current_sales = rolling_current(sales).sum()

        ref_count = rolling_reference(count).mean()
        ref_sales = rolling_reference(sales).mean()

        ref_count_sum = rolling_reference(count).sum()
        ref_sales_sum = rolling_reference(sales).sum()

        current_amount = safe_divide(
            current_sales,
            current_count
        )

        ref_amount = safe_divide(
            ref_sales_sum,
            ref_count_sum
        )

        valid_amount = (
            current_amount.notna()
            & ref_amount.notna()
        )

        out["amount_available"] = (
            valid_amount.astype(int)
        )

        out["count_log_ratio"] = log_ratio(
            current_count / WINDOW_DAYS,
            ref_count
        )

        out["sales_log_ratio"] = log_ratio(
            current_sales / WINDOW_DAYS,
            ref_sales
        )

        out["amount_log_ratio"] = log_ratio(
            current_amount,
            ref_amount
        ).where(valid_amount, 0)

        # 2. 평소 변동 범위 대비 변화

        count_std = rolling_reference(count).std()
        sales_std = rolling_reference(sales).std()

        amount_std = rolling_reference(
            amount,
            min_periods=3
        ).std()

        count_scale = np.maximum(
            count_std / np.sqrt(WINDOW_DAYS),
            ref_count * 0.1
        ).clip(lower=0.25)

        sales_scale = np.maximum(
            sales_std / np.sqrt(WINDOW_DAYS),
            ref_sales * 0.1
        ).clip(lower=1)

        amount_scale = np.maximum(
            amount_std.fillna(0),
            ref_amount * 0.1
        ).clip(lower=1)

        out["count_z"] = (
            current_count / WINDOW_DAYS - ref_count
        ) / count_scale

        out["sales_z"] = (
            current_sales / WINDOW_DAYS - ref_sales
        ) / sales_scale

        out["amount_z"] = (
            (current_amount - ref_amount) / amount_scale
        ).where(valid_amount, 0)

        out["zero_transactions"] = (
            current_count.eq(0)
        ).astype(int)

        out["log_reference_daily_count"] = (
            np.log1p(ref_count)
        )

        # 3. 입점사 활성도 변화

        active = g["active_merchants"]

        current_active = rolling_current(
            active,
            min_periods=1
        ).mean()

        ref_active = rolling_reference(
            active,
            min_periods=1
        ).mean()

        active_available = (
            current_active.notna()
            & ref_active.notna()
        )

        out["active_merchants_available"] = (
            active_available.astype(int)
        )

        out["active_merchant_log_ratio"] = (
            log_ratio(current_active, ref_active)
            .where(active_available, 0)
        )

        # 4. 입점사 거래 집중도 변화
        # 일별 HHI의 최근 평균과 참조 평균 비교

        current_hhi = rolling_current(
            g["merchant_hhi"],
            min_periods=1
        ).mean()

        ref_hhi = rolling_reference(
            g["merchant_hhi"],
            min_periods=1
        ).mean()

        hhi_available = (
            current_hhi.notna()
            & ref_hhi.notna()
        )

        out["merchant_hhi_available"] = (
            hhi_available.astype(int)
        )

        out["merchant_hhi_delta"] = (
            current_hhi - ref_hhi
        ).where(hhi_available, 0)

        current_merchant_coverage = safe_divide(
            rolling_current(
                g["merchant_known_count"]
            ).sum(),
            current_count
        )

        reference_merchant_coverage = safe_divide(
            rolling_reference(
                g["merchant_known_count"]
            ).sum(),
            ref_count_sum
        )

        out["merchant_data_coverage"] = np.minimum(
            current_merchant_coverage.fillna(0),
            reference_merchant_coverage.fillna(0)
        )

        # 5. 결제 구성 변화

        composition_columns = {
            "easy_pay": (
                "easy_pay_count",
                "method_known_count"
            ),
            "installment": (
                "installment_count",
                "installment_known_count"
            ),
            "credit_card": (
                "credit_card_count",
                "card_type_known_count"
            )
        }

        for name, (numerator, denominator) in (
            composition_columns.items()
        ):

            current_numerator = rolling_current(
                g[numerator]
            ).sum()

            current_denominator = rolling_current(
                g[denominator]
            ).sum()

            ref_numerator = rolling_reference(
                g[numerator]
            ).sum()

            ref_denominator = rolling_reference(
                g[denominator]
            ).sum()

            current_share = safe_divide(
                current_numerator,
                current_denominator
            )

            ref_share = safe_divide(
                ref_numerator,
                ref_denominator
            )

            valid_share = (
                current_share.notna()
                & ref_share.notna()
            )

            out[f"{name}_share"] = (
                current_share.fillna(0)
            )

            out[f"{name}_share_delta"] = (
                current_share - ref_share
            ).where(valid_share, 0)

            current_coverage = safe_divide(
                current_denominator,
                current_count
            )

            ref_coverage = safe_divide(
                ref_denominator,
                ref_count_sum
            )

            out[f"{name}_data_coverage"] = np.minimum(
                current_coverage.fillna(0),
                ref_coverage.fillna(0)
            )

        # 6. 공휴일 및 거래 이력 특성

        out = add_calendar_features(
            out,
            g,
            holiday_dates
        )

        # 7. 결과 설명용 정보
        # 모델 학습 변수에는 포함하지 않음

        out["current_count"] = current_count
        out["current_sales"] = current_sales
        out["current_avg_amount"] = current_amount

        out["reference_count"] = ref_count * WINDOW_DAYS
        out["reference_sales"] = ref_sales * WINDOW_DAYS
        out["reference_avg_amount"] = ref_amount

        out["current_active_merchants"] = current_active
        out["reference_active_merchants"] = ref_active

        out["current_merchant_hhi"] = current_hhi
        out["reference_merchant_hhi"] = ref_hhi

        # 탐지 대상 기간 및 관측 가능 시점

        out["window_start"] = (
            out["date"]
            - pd.Timedelta(days=WINDOW_DAYS - 1)
        )

        out["available_at"] = (
            out["date"] + pd.Timedelta(days=1)
        )

        # 기존 거래 규모 기반 통계적 Baseline

        out["baseline_score"] = out[
            ["count_z", "sales_z", "amount_z"]
        ].abs().max(axis=1)

        out = out.dropna(
            subset=PAYMENT_FEATURES
        )

        results.append(out)

    return pd.concat(
        results,
        ignore_index=True
    )


def build_cancel_anomaly_features(
    panel,
    holiday_dates,
    data_cutoff
):

    results = []

    for (industry, platform_id), group in panel.groupby(
        GROUP_COLUMNS
    ):

        g = group.sort_values(
            "date"
        ).reset_index(drop=True)

        out = g[
            GROUP_COLUMNS + ["date"]
        ].copy()

        count = g["transaction_count"].astype(float)
        cancel = g["cancel_count_14d"].astype(float)

        # 1. 최근 7일 및 참조 구간 집계

        current_count = rolling_current(count).sum()
        current_cancel = rolling_current(cancel).sum()

        ref_count = rolling_reference(count).sum()
        ref_cancel = rolling_reference(cancel).sum()

        ref_daily_count = rolling_reference(count).mean()

        current_rate = safe_divide(
            current_cancel,
            current_count
        )

        ref_rate = safe_divide(
            ref_cancel,
            ref_count
        )

        # 2. 취소율 변화

        out["current_cancel_rate"] = current_rate
        out["reference_cancel_rate"] = ref_rate

        out["cancel_rate_delta"] = (
            current_rate - ref_rate
        )

        # 표본이 적거나 취소율이 0인 경우 안정화
        smoothed_current_rate = (
            current_cancel + 0.5
        ) / (current_count + 1)

        smoothed_ref_rate = (
            ref_cancel + 0.5
        ) / (ref_count + 1)

        out["cancel_rate_log_ratio"] = np.log(
            smoothed_current_rate
            / smoothed_ref_rate
        )

        # 3. 표본 수를 고려한 취소율 표준화

        p = smoothed_ref_rate

        standard_error = np.sqrt(
            p * (1 - p)
            * (
                1 / current_count.replace(0, np.nan)
                + 1 / ref_count.replace(0, np.nan)
            )
        ).clip(lower=0.02)

        out["cancel_z"] = (
            out["cancel_rate_delta"] / standard_error
        )

        out["reference_cancel_rate_std"] = (
            rolling_reference(
                g["cancel_rate_14d"],
                min_periods=3
            ).std().fillna(0)
        )

        # 4. 거래량 변화 및 관측 규모

        out["count_log_ratio"] = log_ratio(
            current_count / WINDOW_DAYS,
            ref_daily_count
        )

        out["log_current_count"] = (
            np.log1p(current_count)
        )

        out["log_reference_daily_count"] = (
            np.log1p(ref_daily_count)
        )

        # 5. 공휴일 및 거래 이력 특성

        out = add_calendar_features(
            out,
            g,
            holiday_dates
        )

        # 6. 결과 설명용 데이터

        out["current_count"] = current_count
        out["current_cancel_count"] = current_cancel

        out["reference_count"] = ref_count
        out["reference_cancel_count"] = ref_cancel

        out["window_start"] = (
            out["date"]
            - pd.Timedelta(days=WINDOW_DAYS - 1)
        )

        out["available_at"] = (
            out["date"]
            + pd.Timedelta(days=CANCEL_OBSERVATION_DAYS + 1)
        )

        # 취소율 기반 통계적 Baseline
        out["baseline_score"] = (
            out["cancel_z"].abs()
        )

        # 관측 완료 및 최소 표본 수 조건

        out = out.loc[
            out["available_at"].le(
                pd.Timestamp(data_cutoff)
            )
            & current_count.ge(MIN_CANCEL_COUNT)
            & ref_count.ge(MIN_CANCEL_COUNT)
        ]

        out = out.dropna(
            subset=CANCEL_FEATURES
        )

        results.append(out)

    return pd.concat(
        results,
        ignore_index=True
    )


def calculate_anomaly_scores(
    model,
    rows,
    feature_columns,
    algorithm
):

    if algorithm == "Z-score":

        scores = rows[
            "baseline_score"
        ].to_numpy(dtype=float)

    else:

        X = rows[feature_columns].to_numpy(
            dtype=np.float64
        )

        scores = -model.score_samples(X)

    assert np.isfinite(scores).all()

    return scores


def calculate_change_pct(current, reference):

    return np.where(
        reference > 0,
        (current - reference)
        / reference * 100,
        np.nan
    )


def analyze_merchant_contribution(frame, alert):

    end = pd.Timestamp(alert["date"])
    start = pd.Timestamp(alert["window_start"])

    reference_days = int(alert["reference_days"])

    reference_end = start - pd.Timedelta(days=1)

    reference_start = (
        start - pd.Timedelta(days=reference_days)
    )

    source = frame.loc[
        frame["industry"].eq(alert["industry"])
        & frame["platform_id"].eq(alert["platform_id"])
    ].copy()

    source["date"] = pd.to_datetime(
        source["payment_date"]
    ).dt.normalize()

    source["merchant_id"] = (
        source["merchant_id"]
        .astype("string")
        .fillna("[입점사 미확인]")
    )

    current = (
        source.loc[
            source["date"].between(start, end)
        ]
        .groupby("merchant_id")
        .agg(
            current_sales=("payment_amount", "sum"),
            current_count=("transaction_key", "size")
        )
    )

    reference = (
        source.loc[
            source["date"].between(
                reference_start,
                reference_end
            )
        ]
        .groupby("merchant_id")
        .agg(
            reference_sales=("payment_amount", "sum"),
            reference_count=("transaction_key", "size")
        )
    )

    # 참조 기간을 최근 7일과 동일한 규모로 환산

    reference = (
        reference * WINDOW_DAYS / reference_days
    )

    result = current.join(
        reference,
        how="outer"
    ).fillna(0)

    result["sales_delta"] = (
        result["current_sales"]
        - result["reference_sales"]
    )

    result["count_delta"] = (
        result["current_count"]
        - result["reference_count"]
    )

    total_absolute_change = (
        result["sales_delta"].abs().sum()
    )

    result["contribution_share"] = (
        result["sales_delta"].abs()
        / total_absolute_change
        if total_absolute_change > 0
        else 0
    )

    result["absolute_sales_delta"] = (
        result["sales_delta"].abs()
    )

    return (
        result.sort_values(
            "absolute_sales_delta",
            ascending=False
        )
        .reset_index()
    )



# 저장된 최종 모델 불러오기

def load_anomaly_models(model_path):

    bundle = joblib.load(model_path)

    if bundle["sklearn_version"] != sklearn.__version__:

        raise ValueError(
            "학습 환경과 scikit-learn 버전이 다릅니다."
        )

    return bundle


# 신규 거래 데이터의 이상징후 점수 계산

def predict_anomaly_features(features, bundle, family):

    config = bundle["models"][family]

    result = features.copy()

    if result.empty:

        return result.assign(
            anomaly_score=np.nan,
            threshold=config["threshold"],
            is_detected=False,
            baseline_detected=False
        )

    scores = calculate_anomaly_scores(
        config["model"],
        result,
        config["feature_columns"],
        config["algorithm"]
    )

    result["anomaly_score"] = scores

    result["threshold"] = config["threshold"]

    result["is_detected"] = (
        scores > config["threshold"]
    )

    result["baseline_detected"] = (
        result["baseline_score"]
        > bundle["baseline_thresholds"][family]
    )

    result["family"] = family
    result["algorithm"] = config["algorithm"]

    return result


# 플랫폼 복합 거래 및 취소율 이상징후 탐지

def detect_platform_anomalies(
    transactions,
    coverage,
    holiday_dates,
    data_cutoff,
    bundle
):

    panel = build_anomaly_daily_panel(
        transactions,
        coverage,
        data_cutoff
    )

    payment = build_payment_anomaly_features(
        panel,
        holiday_dates
    )

    cancel = build_cancel_anomaly_features(
        panel,
        holiday_dates,
        data_cutoff
    )

    return {
        "payment": predict_anomaly_features(
            payment, bundle, "payment"
        ),
        "cancel": predict_anomaly_features(
            cancel, bundle, "cancel"
        )
    }
