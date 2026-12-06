# 입점사 군집 분석 학습 및 추론 모듈
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA

GROUP_COLUMNS = ['industry', 'platform_id', 'merchant_id']
WINDOW_DAYS = 28
MIN_HISTORY_DAYS = 14
MIN_REFERENCE_DAYS = 14
MIN_TRANSACTION_COUNT = 5
CANCEL_OBSERVATION_DAYS = 14
MERCHANT_FEATURES = ['log_daily_sales', 'log_daily_count', 'log_avg_payment_amount', 'sales_growth_log', 'count_growth_log', 'sales_cv', 'count_cv', 'active_day_ratio', 'cancel_rate_14d', 'easy_pay_share', 'credit_card_share', 'installment_share']
RANDOM_STATE = 42
def build_merchant_daily_panel(
    frame,
    coverage,
    data_cutoff
):

    cutoff = pd.Timestamp(data_cutoff)

    source = frame.dropna(
        subset=GROUP_COLUMNS
    ).copy()

    source = source.loc[
        source["payment_at"].lt(cutoff)
    ].copy()

    source["date"] = pd.to_datetime(
        source["payment_date"]
    ).dt.normalize()

    # 결제 후 14일 이내 취소 여부

    observation_end = (
        source["payment_at"]
        + pd.Timedelta(days=CANCEL_OBSERVATION_DAYS)
    )

    source["cancel_14d"] = (
        source["canceled_at"].notna()
        & source["canceled_at"].ge(
            source["payment_at"]
        )
        & source["canceled_at"].lt(
            observation_end
        )
        & source["canceled_at"].lt(cutoff)
    ).astype(int)

    # 결제수단

    method = (
        source["payment_method"]
        .astype("string")
        .str.upper()
    )

    source["method_known"] = (
        method.isin(["CARD", "EASY_PAY"])
    ).astype(int)

    source["easy_pay_flag"] = (
        method.eq("EASY_PAY")
        .fillna(False)
        .astype(int)
    )

    # 신용카드·체크카드

    card_type = (
        source["card_type"]
        .astype("string")
        .str.upper()
    )

    source["card_type_known"] = (
        card_type.isin(["CREDIT", "DEBIT"])
    ).astype(int)

    source["credit_card_flag"] = (
        card_type.eq("CREDIT")
        .fillna(False)
        .astype(int)
    )

    # 할부

    installment = pd.to_numeric(
        source["installment_months"],
        errors="coerce"
    )

    source["installment_known"] = (
        installment.notna()
        & installment.ge(0)
    ).astype(int)

    source["installment_flag"] = (
        installment.gt(1)
    ).astype(int)

    # 입점사·일자별 거래 집계

    aggregated = (
        source.groupby(
            GROUP_COLUMNS + ["date"]
        )
        .agg(
            gross_sales=("payment_amount", "sum"),
            transaction_count=("transaction_key", "size"),

            cancel_count_14d=("cancel_14d", "sum"),

            method_known_count=("method_known", "sum"),
            easy_pay_count=("easy_pay_flag", "sum"),

            card_type_known_count=("card_type_known", "sum"),
            credit_card_count=("credit_card_flag", "sum"),

            installment_known_count=("installment_known", "sum"),
            installment_count=("installment_flag", "sum")
        )
        .reset_index()
    )

    # 입점사별 연속적인 관측 기간 구성

    calendar_frames = []

    for meta in coverage.to_dict("records"):

        start = pd.Timestamp(
            meta["start_date"]
        ).normalize()

        end = pd.Timestamp(
            meta["end_date"]
        ).normalize()

        if start > end:
            raise ValueError("잘못된 관측 기간")

        if end + pd.Timedelta(days=1) > cutoff:
            raise ValueError("관측이 완료되지 않은 날짜 포함")

        calendar = pd.DataFrame({
            "date": pd.date_range(
                start, end, freq="D"
            )
        })

        for column in GROUP_COLUMNS:

            calendar[column] = meta[column]

        calendar_frames.append(calendar)

    if not calendar_frames:
        raise ValueError("분석 가능한 입점사 없음")

    calendar = pd.concat(
        calendar_frames,
        ignore_index=True
    )

    panel = calendar.merge(
        aggregated,
        on=GROUP_COLUMNS + ["date"],
        how="left",
        validate="one_to_one"
    )

    metric_columns = [
        column
        for column in aggregated.columns
        if column not in GROUP_COLUMNS + ["date"]
    ]

    panel[metric_columns] = (
        panel[metric_columns].fillna(0)
    )

    # 평균 결제금액

    panel["avg_payment_amount"] = (
        panel["gross_sales"]
        / panel["transaction_count"].replace(0, np.nan)
    )

    # 거래 활성 여부

    panel["active_day"] = (
        panel["transaction_count"].gt(0)
    ).astype(int)

    # 취소 관측 완료 시점

    panel["cancel_available_at"] = (
        panel["date"]
        + pd.Timedelta(days=CANCEL_OBSERVATION_DAYS + 1)
    )

    panel["cancel_matured"] = (
        panel["cancel_available_at"].le(cutoff)
    )

    panel.loc[
        ~panel["cancel_matured"],
        "cancel_count_14d"
    ] = np.nan

    return (
        panel.sort_values(
            GROUP_COLUMNS + ["date"]
        )
        .reset_index(drop=True)
    )


def build_merchant_features(panel, as_of):

    cutoff = pd.Timestamp(as_of).normalize()

    source = panel.loc[
        panel["date"].lt(cutoff)
        & panel["date"].ge(
            cutoff - pd.Timedelta(days=WINDOW_DAYS * 2)
        )
    ]

    results = []

    for keys, group in source.groupby(GROUP_COLUMNS):

        g = group.sort_values("date")

        # 최근 최대 28일
        current = g.loc[
            g["date"].ge(
                cutoff - pd.Timedelta(days=WINDOW_DAYS)
            )
        ]

        # 직전 최대 28일
        reference = g.loc[
            g["date"].lt(
                cutoff - pd.Timedelta(days=WINDOW_DAYS)
            )
        ]

        history_days = len(current)
        reference_days = len(reference)

        if history_days < MIN_HISTORY_DAYS:
            continue

        expected_dates = pd.date_range(
            cutoff - pd.Timedelta(days=history_days),
            cutoff - pd.Timedelta(days=1),
            freq="D"
        )

        # 연속적인 관측 이력이 없는 경우 제외
        if not pd.DatetimeIndex(
            current["date"]
        ).equals(expected_dates):
            continue

        total_sales = current["gross_sales"].sum()
        total_count = current["transaction_count"].sum()

        if total_count < MIN_TRANSACTION_COUNT:
            continue

        daily_sales = total_sales / history_days
        daily_count = total_count / history_days

        avg_amount = total_sales / total_count

        # 성장성
        sales_growth = np.nan
        count_growth = np.nan

        growth_available = (
            reference_days >= MIN_REFERENCE_DAYS
            and reference["date"].diff().dropna().eq(
                pd.Timedelta(days=1)
            ).all()
            and reference["date"].max()
            == current["date"].min() - pd.Timedelta(days=1)
        )

        if growth_available:

            ref_sales = reference["gross_sales"].mean()
            ref_count = reference["transaction_count"].mean()

            if ref_sales > 0:

                sales_growth = np.log(
                    (daily_sales + 1)
                    / (ref_sales + 1)
                )

            if ref_count > 0:

                count_growth = np.log(
                    (daily_count + 0.1)
                    / (ref_count + 0.1)
                )

        # 거래 안정성: 변동계수
        sales_cv = (
            current["gross_sales"].std(ddof=0)
            / max(daily_sales, 1)
        )

        count_cv = (
            current["transaction_count"].std(ddof=0)
            / max(daily_count, 0.1)
        )

        # 거래 활성도
        active_day_ratio = current["active_day"].mean()

        # 분석 시점에 취소 관측이 완료된 최근 최대 28일
        cancel_cohort = g.loc[
            g["cancel_available_at"].le(cutoff)

            & g["date"].ge(
                cutoff - pd.Timedelta(
                    days=WINDOW_DAYS + CANCEL_OBSERVATION_DAYS
                )
            )

            & g["cancel_count_14d"].notna()
        ]

        cancel_eligible_count = (
            cancel_cohort["transaction_count"].sum()
        )

        cancel_count = (
            cancel_cohort["cancel_count_14d"].sum()
        )

        cancel_rate = (
            cancel_count / cancel_eligible_count
            if cancel_eligible_count >= MIN_TRANSACTION_COUNT
            else np.nan
        )

        # 결제 구성 비율
        def calculate_share(numerator, denominator):

            n = current[numerator].sum()
            d = current[denominator].sum()

            return n / d if d > 0 else np.nan

        easy_pay_share = calculate_share(
            "easy_pay_count",
            "method_known_count"
        )

        credit_card_share = calculate_share(
            "credit_card_count",
            "card_type_known_count"
        )

        installment_share = calculate_share(
            "installment_count",
            "installment_known_count"
        )

        row = dict(zip(GROUP_COLUMNS, keys))

        row.update({

            "as_of": cutoff,
            "history_days": history_days,
            "reference_days": reference_days,

            # 군집 학습 변수
            "log_daily_sales": np.log1p(daily_sales),
            "log_daily_count": np.log1p(daily_count),
            "log_avg_payment_amount": np.log1p(avg_amount),

            "sales_growth_log": sales_growth,
            "count_growth_log": count_growth,

            "sales_cv": sales_cv,
            "count_cv": count_cv,

            "active_day_ratio": active_day_ratio,

            "cancel_rate_14d": cancel_rate,

            "easy_pay_share": easy_pay_share,
            "credit_card_share": credit_card_share,
            "installment_share": installment_share,

            # 결과 설명용 원본 지표
            "gross_sales": total_sales,
            "transaction_count": total_count,

            "daily_sales": daily_sales,
            "daily_count": daily_count,
            "avg_payment_amount": avg_amount,

            "cancel_eligible_count": cancel_eligible_count,
            "cancel_count_14d": cancel_count,

            # 데이터 확보 수준
            "growth_available": (
                pd.notna(sales_growth)
                and pd.notna(count_growth)
            ),

            "cancel_available": pd.notna(cancel_rate),

            "easy_pay_coverage": (
                current["method_known_count"].sum()
                / total_count
            ),

            "credit_card_coverage": (
                current["card_type_known_count"].sum()
                / total_count
            ),

            "installment_coverage": (
                current["installment_known_count"].sum()
                / total_count
            )
        })

        results.append(row)

    return pd.DataFrame(results)




# 저장된 모델 로딩

def load_merchant_model(model_path):

    bundle = joblib.load(model_path)

    if bundle["sklearn_version"] != sklearn.__version__:

        raise ValueError(
            "학습 환경과 scikit-learn 버전이 다릅니다."
        )

    return bundle


# 기존 모델 기반 입점사 군집 추론

def predict_merchant_clusters(features, bundle):

    result = features.copy()

    if result.empty:

        return result.assign(
            cluster=pd.Series(dtype=int),
            cluster_name=pd.Series(dtype=str),
            PC1=pd.Series(dtype=float),
            PC2=pd.Series(dtype=float)
        )

    X = bundle["preprocessor"].transform(
        result[bundle["feature_columns"]]
    )

    if not np.isfinite(X).all():
        raise ValueError("유효하지 않은 독립변수")

    result["cluster"] = bundle["model"].predict(X)

    result["cluster_name"] = (
        result["cluster"].map(bundle["cluster_names"])
    )

    coordinates = bundle["pca"].transform(X)

    result["PC1"] = coordinates[:, 0]
    result["PC2"] = coordinates[:, 1]

    return result


# 실제 DB 거래 데이터 기반 군집 추론

def analyze_merchant_clusters(
    transactions,
    coverage,
    as_of,
    bundle
):

    panel = build_merchant_daily_panel(
        transactions,
        coverage,
        as_of
    )

    features = build_merchant_features(
        panel,
        as_of
    )

    return predict_merchant_clusters(
        features,
        bundle
    )


# 실제 DB 데이터 기반 군집 재학습
# 일반 조회 API와 분리하여 실행

def train_merchant_model(
    features,
    n_clusters=3,
    training_data="db"
):

    if features.empty or len(features) <= n_clusters:

        raise ValueError(
            "군집 학습에 필요한 표본이 부족합니다."
        )

    X_raw = features[MERCHANT_FEATURES]

    if not X_raw.notna().any().all():

        raise ValueError(
            "관측값이 전혀 없는 독립변수가 있습니다."
        )

    preprocessor = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler()
    )

    X = preprocessor.fit_transform(X_raw)

    if not np.isfinite(X).all():
        raise ValueError("유효하지 않은 학습 데이터")

    if len(np.unique(X, axis=0)) < n_clusters:
        raise ValueError("서로 다른 학습 표본 부족")

    model = KMeans(
        n_clusters=n_clusters,
        n_init=10,
        random_state=RANDOM_STATE
    )

    model.fit(X)

    if len(np.unique(model.labels_)) != n_clusters:
        raise ValueError("요청한 군집 수 형성 실패")

    if not np.isfinite(model.cluster_centers_).all():
        raise ValueError("유효하지 않은 군집 중심")

    pca = PCA(
        n_components=2,
        svd_solver="full"
    )

    pca.fit(X)

    return {

        "algorithm": "K-Means",
        "n_clusters": n_clusters,

        "model": model,
        "preprocessor": preprocessor,
        "pca": pca,

        "feature_columns": MERCHANT_FEATURES,

        "cluster_names": {
            i: f"군집 {i}"
            for i in range(n_clusters)
        },

        "window_days": WINDOW_DAYS,
        "min_history_days": MIN_HISTORY_DAYS,
        "min_reference_days": MIN_REFERENCE_DAYS,
        "min_transaction_count": MIN_TRANSACTION_COUNT,
        "cancel_observation_days": CANCEL_OBSERVATION_DAYS,

        "sklearn_version": sklearn.__version__,
        "training_data": training_data
    }
