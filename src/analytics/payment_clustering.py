# 결제 패턴 군집 및 연관규칙 분석 모듈
import numpy as np
import pandas as pd
import joblib
import sklearn
from itertools import combinations
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.metrics import davies_bouldin_score
from sklearn.metrics import calinski_harabasz_score
from threadpoolctl import threadpool_limits

AMOUNT_FEATURES = ['log_payment_amount']
TIME_FEATURES = ['hour_sin', 'hour_cos', 'is_weekend']
CATEGORICAL_FEATURES = ['method_group', 'card_type_group', 'card_owner_group', 'installment_group']
PAYMENT_FEATURES = ['log_payment_amount', 'hour_sin', 'hour_cos', 'is_weekend', 'method_group', 'card_type_group', 'card_owner_group', 'installment_group']
PAYMENT_FEATURES_B = ['log_payment_amount', 'hour_sin', 'hour_cos', 'is_weekend', 'method_group', 'card_type_group', 'card_owner_group', 'installment_group', 'log_relative_amount']
CATEGORY_VALUES = {'method_group': ['CARD', 'EASY_PAY', 'UNKNOWN'], 'card_type_group': ['CREDIT', 'DEBIT', 'UNKNOWN'], 'card_owner_group': ['PERSONAL', 'CORPORATE', 'UNKNOWN'], 'installment_group': ['ONE_TIME', 'SHORT', 'MEDIUM', 'LONG', 'UNKNOWN']}
FEATURE_WEIGHTS_B = {'absolute_amount': 0.25, 'relative_amount': 0.8, 'time': 0.8, 'method': 0.9, 'card_type': 0.45, 'card_owner': 0.8, 'installment': 0.8}
INDUSTRY_NAMES = {'AIR': '항공', 'ACC': '숙박', 'PHM': '의약품', 'PRF': '공연', 'TRV': '여행', 'DLV': '배달'}
WOORI_ALIASES = {'우리카드', 'WOORICARD', '우리', 'WOORI'}
TIME_TARGETS = {'target_night': '심야', 'target_morning': '오전', 'target_afternoon': '오후', 'target_evening': '저녁'}
RULE_FEATURES = ['industry', 'time_band', 'day_group', 'method_group', 'card_type_group', 'card_owner_group', 'installment_group']
RULE_TARGETS = {'target_easy_pay': {'name': '간편결제 이용', 'exclude': ['method_group']}, 'target_corporate': {'name': '법인카드 이용', 'exclude': ['card_owner_group']}, 'target_installment': {'name': '할부 이용', 'exclude': ['installment_group', 'card_type_group']}, 'target_woori': {'name': '우리카드 이용', 'exclude': []}, 'target_night': {'name': '심야 결제', 'exclude': ['time_band']}, 'target_morning': {'name': '오전 결제', 'exclude': ['time_band']}, 'target_afternoon': {'name': '오후 결제', 'exclude': ['time_band']}, 'target_evening': {'name': '저녁 결제', 'exclude': ['time_band']}}
RULE_RESULT_COLUMNS = ['antecedent', 'consequent', 'condition_size', 'condition_count', 'joint_count', 'support', 'confidence', 'baseline', 'lift', 'overall_baseline', 'overall_lift', 'comparison_scope', 'coverage']
MIN_SUPPORT = 0.005
MIN_CONDITION_COUNT = 100
MIN_JOINT_COUNT = 50
MIN_POSITIVE_LIFT = 1.2
MAX_NEGATIVE_LIFT = 0.8
RANDOM_STATE = 42
CPU_THREADS = 2
BATCH_SIZE = 50000
MAX_TRAIN_ROWS = 20000
def build_payment_features(frame):

    required_columns = [
        "transaction_key",
        "payment_amount",
        "payment_at",
        "payment_method",
        "card_type",
        "card_owner_type",
        "installment_months"
    ]

    missing_columns = set(required_columns) - set(frame.columns)

    if missing_columns:

        raise ValueError(
            f"필수 컬럼 누락: {missing_columns}"
        )

    result = frame.copy()

    # 1. 결제금액 로그 변환

    amount = pd.to_numeric(
        result["payment_amount"],
        errors="coerce"
    ).astype(float)

    if not (
        np.isfinite(amount).all()
        and amount.gt(0).all()
    ):

        raise ValueError("유효하지 않은 결제금액")

    result["log_payment_amount"] = np.log1p(
        amount
    )

    # 2. 결제 시간 특성
    # 공통 전처리에서 KST로 변환된 시간 사용

    payment_at = pd.to_datetime(
        result["payment_at"],
        errors="coerce"
    )

    if payment_at.isna().any():

        raise ValueError("유효하지 않은 결제 시각")

    if payment_at.dt.tz is not None:

        payment_at = (
            payment_at.dt.tz_convert("Asia/Seoul")
            .dt.tz_localize(None)
        )

    hour = (
        payment_at.dt.hour
        + payment_at.dt.minute / 60
    )

    result["payment_hour"] = payment_at.dt.hour

    result["hour_sin"] = np.sin(
        2 * np.pi * hour / 24
    )

    result["hour_cos"] = np.cos(
        2 * np.pi * hour / 24
    )

    result["is_weekend"] = (
        payment_at.dt.dayofweek.ge(5)
    ).astype(int)

    result["feature_date"] = (
        payment_at.dt.normalize()
    )

    # 3. 범주형 데이터 정규화

    def normalize_category(series, allowed):

        values = (
            series.astype("string")
            .str.strip()
            .str.upper()
        )

        return (
            values.where(
                values.isin(allowed),
                "UNKNOWN"
            )
            .fillna("UNKNOWN")
            .astype(str)
        )

    result["method_group"] = normalize_category(
        result["payment_method"],
        ["CARD", "EASY_PAY"]
    )

    result["card_type_group"] = normalize_category(
        result["card_type"],
        ["CREDIT", "DEBIT"]
    )

    result["card_owner_group"] = normalize_category(
        result["card_owner_type"],
        ["PERSONAL", "CORPORATE"]
    )

    # 4. 할부 기간 분류

    installment = pd.to_numeric(
        result["installment_months"],
        errors="coerce"
    ).astype(float)

    valid_installment = (
        np.isfinite(installment)
        & installment.ge(0)
        & installment.mod(1).eq(0)
    )

    result["installment_group"] = np.select(

        [
            valid_installment & installment.le(1),

            valid_installment & installment.between(2, 3),

            valid_installment & installment.between(4, 6),

            valid_installment & installment.ge(7)
        ],

        [
            "ONE_TIME",
            "SHORT",
            "MEDIUM",
            "LONG"
        ],

        default="UNKNOWN"
    )

    # 5. 분석 가능 정보 비율
    # 모델 학습에는 사용하지 않음

    result["feature_coverage"] = (
        result[CATEGORICAL_FEATURES]
        .ne("UNKNOWN")
        .mean(axis=1)
    )

    return result


def add_relative_amount_features(
    frame,
    industry_medians,
    global_median
):

    result = frame.copy()

    reference = (
        result["industry"].map(industry_medians)
    )

    result["industry_reference_available"] = (
        reference.notna()
    )

    result["industry_amount_reference"] = (
        reference.fillna(global_median)
        .astype(float)
    )

    result["relative_amount"] = (
        result["payment_amount"].astype(float)
        / result["industry_amount_reference"]
    )

    result["log_relative_amount"] = np.log(
        result["relative_amount"]
    )

    return result


def create_payment_preprocessor_b():

    transformers = [

        (
            "absolute_amount",
            StandardScaler(),
            ["log_payment_amount"]
        ),

        (
            "relative_amount",
            StandardScaler(),
            ["log_relative_amount"]
        ),

        (
            "time",
            "passthrough",
            TIME_FEATURES
        )
    ]

    category_groups = {

        "method": "method_group",
        "card_type": "card_type_group",
        "card_owner": "card_owner_group",
        "installment": "installment_group"
    }

    for name, column in category_groups.items():

        transformers.append((

            name,

            OneHotEncoder(
                categories=[CATEGORY_VALUES[column]],
                handle_unknown="ignore",
                sparse_output=False,
                dtype=np.float64
            ),

            [column]
        ))

    return ColumnTransformer(

        transformers=transformers,

        transformer_weights=FEATURE_WEIGHTS_B,

        remainder="drop"
    )


def evaluate_clustering(X, labels):

    labels = np.asarray(labels)

    counts = pd.Series(labels).value_counts()

    actual_clusters = len(counts)

    result = {

        "actual_clusters": actual_clusters,

        "min_cluster_share": (
            counts.min() / len(labels)
        ),

        "max_cluster_share": (
            counts.max() / len(labels)
        )
    }

    if not 2 <= actual_clusters < len(X):

        result.update({
            "silhouette": np.nan,
            "davies_bouldin": np.nan,
            "calinski_harabasz": np.nan
        })

        return result

    result.update({

        "silhouette": silhouette_score(
            X,
            labels
        ),

        "davies_bouldin": davies_bouldin_score(
            X,
            labels
        ),

        "calinski_harabasz": calinski_harabasz_score(
            X,
            labels
        )
    })

    return result


def category_share(series, target):

    known = series.dropna()
    known = known.loc[known.ne("UNKNOWN")]

    return (
        known.isin(target).mean()
        if len(known) > 0
        else np.nan
    )


def summarize_payment_clusters(frame):

    profiles = (
        frame.groupby("cluster")
        .agg(
            transaction_count=("transaction_key", "size"),

            gross_sales=("payment_amount", "sum"),

            avg_payment_amount=("payment_amount", "mean"),

            median_payment_amount=("payment_amount", "median"),

            easy_pay_share=(
                "method_group",
                lambda x: category_share(x, ["EASY_PAY"])
            ),

            credit_card_share=(
                "card_type_group",
                lambda x: category_share(x, ["CREDIT"])
            ),

            corporate_card_share=(
                "card_owner_group",
                lambda x: category_share(x, ["CORPORATE"])
            ),

            installment_share=(
                "installment_group",
                lambda x: category_share(
                    x,
                    ["SHORT", "MEDIUM", "LONG"]
                )
            ),

            weekend_share=("is_weekend", "mean"),

            feature_coverage=("feature_coverage", "mean")
        )
    )

    profiles["transaction_share"] = (
        profiles["transaction_count"]
        / profiles["transaction_count"].sum()
    )

    profiles["sales_share"] = (
        profiles["gross_sales"]
        / profiles["gross_sales"].sum()
    )

    return profiles


def summarize_relative_clusters(frame):

    profiles = summarize_payment_clusters(frame)

    profiles["median_relative_amount"] = (
        frame.loc[
            frame["industry_reference_available"]
        ]
        .groupby("cluster")["relative_amount"]
        .median()
    )

    profiles["industry_reference_coverage"] = (
        frame.groupby("cluster")[
            "industry_reference_available"
        ].mean()
    )

    profiles["evening_share"] = (
        frame.assign(
            evening=frame["payment_hour"].between(18, 23)
        )
        .groupby("cluster")["evening"].mean()
    )

    profiles["business_hour_share"] = (
        frame.assign(
            business_hour=(
                frame["payment_hour"].between(9, 17)
                & frame["is_weekend"].eq(0)
            )
        )
        .groupby("cluster")["business_hour"].mean()
    )

    return profiles


def normalize_label(series):

    values = (
        series.astype("string")
        .str.strip()
        .str.upper()
    )

    return values.mask(
        values.isin([
            "", "UNKNOWN", "NONE", "NULL",
            "NAN", "N/A", "정보 없음"
        ])
    )


def summarize_woori_by_group(frame, group_columns):

    result = (
        frame.groupby(
            group_columns,
            dropna=False
        )
        .agg(
            transaction_count=("transaction_key", "size"),
            known_issuer_count=("issuer_known", "sum"),
            woori_count=("is_woori_card", "sum")
        )
    )

    result["issuer_coverage"] = (
        result["known_issuer_count"]
        / result["transaction_count"]
    )

    result["woori_share"] = (
        result["woori_count"]
        / result["known_issuer_count"].replace(0, np.nan)
    )

    total_known = frame["issuer_known"].sum()

    overall_share = (
        frame["is_woori_card"].sum() / total_known
        if total_known > 0
        else np.nan
    )

    result["overall_woori_share"] = overall_share

    result["woori_lift"] = (
        result["woori_share"] / overall_share
        if pd.notna(overall_share) and overall_share > 0
        else np.nan
    )

    return result


def build_association_features(frame):

    source = frame

    result = pd.DataFrame(index=source.index)

    # 산업
    result["industry"] = (
        source["industry"].map(INDUSTRY_NAMES)
    )

    # 결제 시간대
    result["time_band"] = np.select(
        [
            source["payment_hour"].between(0, 5),
            source["payment_hour"].between(6, 11),
            source["payment_hour"].between(12, 17),
            source["payment_hour"].between(18, 23)
        ],
        ["심야", "오전", "오후", "저녁"],
        default="UNKNOWN"
    )

    result["time_band"] = (
        result["time_band"].replace("UNKNOWN", np.nan)
    )

    # 평일 및 주말
    result["day_group"] = (
        source["is_weekend"].map({
            0: "평일",
            1: "주말"
        })
    )

    # 결제 관련 범주형 특성
    for column in CATEGORICAL_FEATURES:

        result[column] = (
            source[column].replace("UNKNOWN", np.nan)
        )

    # 간편결제 이용
    result["target_easy_pay"] = (
        source["method_group"]
        .eq("EASY_PAY")
        .astype(float)
        .where(result["method_group"].notna())
    )

    # 법인카드 이용
    result["target_corporate"] = (
        source["card_owner_group"]
        .eq("CORPORATE")
        .astype(float)
        .where(result["card_owner_group"].notna())
    )

    # 할부 이용
    result["target_installment"] = (
        source["installment_group"]
        .isin(["SHORT", "MEDIUM", "LONG"])
        .astype(float)
        .where(result["installment_group"].notna())
    )

    # 우리카드 이용
    issuer = normalize_label(
        source["card_issuer"]
    ).str.replace(r"[\s_-]+", "", regex=True)

    result["target_woori"] = (
        issuer.isin(WOORI_ALIASES)
        .astype(float)
        .where(issuer.notna())
    )

    # 시간대별 결제를 결과 변수로 추가
    for target, time_name in TIME_TARGETS.items():

        result[target] = (
            result["time_band"]
            .eq(time_name)
            .astype(float)
            .where(result["time_band"].notna())
        )

    return result


def mine_payment_rules(frame):

    results = []

    for target, config in RULE_TARGETS.items():

        allowed = [
            column for column in RULE_FEATURES
            if column not in config["exclude"]
        ]

        # 조건 1~3개 조합 탐색
        condition_sets = [
            cols
            for size in [1, 2, 3]
            for cols in combinations(allowed, size)
        ]

        for cols in condition_sets:

            cols = list(cols)

            eligible = frame[
                cols + [target]
            ].dropna()

            if eligible.empty:
                continue

            total = len(eligible)

            overall_baseline = eligible[target].mean()

            if not 0 < overall_baseline < 1:
                continue

            grouped = (
                eligible.groupby(
                    cols,
                    observed=True
                )[target]
                .agg(["size", "sum"])
                .reset_index()
                .rename(columns={
                    "size": "condition_count",
                    "sum": "joint_count"
                })
            )

            # 지지도
            grouped["support"] = (
                grouped["joint_count"] / total
            )

            # 신뢰도
            grouped["confidence"] = (
                grouped["joint_count"]
                / grouped["condition_count"]
            )

            # 전체 평균 대비 향상도
            grouped["overall_baseline"] = (
                overall_baseline
            )

            grouped["overall_lift"] = (
                grouped["confidence"]
                / overall_baseline
            )

            # 산업이 포함된 복합 조건은
            # 해당 산업의 평균 이용률과 비교
            if "industry" in cols and len(cols) > 1:

                industry_baseline = (
                    eligible.groupby("industry")[target]
                    .mean()
                )

                grouped["baseline"] = (
                    grouped["industry"]
                    .map(industry_baseline)
                )

                grouped["comparison_scope"] = (
                    "산업 평균 대비"
                )

            else:

                grouped["baseline"] = overall_baseline

                grouped["comparison_scope"] = (
                    "전체 평균 대비"
                )

            # 최종 비교 기준 향상도
            grouped["lift"] = (
                grouped["confidence"]
                / grouped["baseline"].replace(0, np.nan)
            )

            # 분석 가능 데이터 비율
            grouped["coverage"] = total / len(frame)

            # 연관규칙 조건 및 결과
            grouped["antecedent"] = grouped.apply(
                lambda row: " + ".join(
                    f"{column}={row[column]}"
                    for column in cols
                ),
                axis=1
            )

            grouped["consequent"] = config["name"]

            grouped["condition_size"] = len(cols)

            results.append(
                grouped[RULE_RESULT_COLUMNS]
            )

    if not results:

        return pd.DataFrame(
            columns=RULE_RESULT_COLUMNS
        )

    return pd.concat(
        results,
        ignore_index=True
    )




# 저장된 결제 군집 모델 로딩

def load_payment_model(model_path):

    bundle = joblib.load(model_path)

    if bundle["sklearn_version"] != sklearn.__version__:

        raise ValueError(
            "학습 환경과 scikit-learn 버전이 다릅니다."
        )

    return bundle


# 결제 패턴 군집 추론

def predict_payment_clusters(
    features,
    bundle,
    include_pca=False
):

    result = add_relative_amount_features(
        features,
        bundle["industry_amount_medians"],
        bundle["global_amount_median"]
    )

    if result.empty:

        result["cluster"] = pd.Series(dtype=int)

        result["cluster_name"] = pd.Series(dtype=str)

        if include_pca:

            result["PC1"] = pd.Series(dtype=float)

            result["PC2"] = pd.Series(dtype=float)

        return result

    labels = []
    coordinates = []

    with threadpool_limits(limits=CPU_THREADS):

        for start in range(
            0, len(result), BATCH_SIZE
        ):

            batch = result.iloc[
                start:start + BATCH_SIZE
            ]

            X = bundle["preprocessor"].transform(
                batch[bundle["feature_columns"]]
            )

            if not np.isfinite(X).all():

                raise ValueError(
                    "유효하지 않은 독립변수"
                )

            labels.append(
                bundle["model"].predict(X)
            )

            if include_pca:

                coords = bundle["pca"].transform(X)

                if not np.isfinite(coords).all():

                    raise ValueError(
                        "유효하지 않은 PCA 좌표"
                    )

                coordinates.append(coords)

    result["cluster"] = np.concatenate(labels)

    result["cluster_name"] = (
        result["cluster"].map(
            bundle["cluster_names"]
        )
    )

    if include_pca:

        coords = np.concatenate(
            coordinates,
            axis=0
        )

        result["PC1"] = coords[:, 0]
        result["PC2"] = coords[:, 1]

    return result


# 공통 전처리가 완료된 거래 데이터 군집화

def analyze_payment_clusters(
    transactions,
    bundle,
    include_pca=False
):

    features = build_payment_features(
        transactions
    )

    return predict_payment_clusters(
        features,
        bundle,
        include_pca=include_pca
    )


# 실제 DB 데이터 기반 군집 재학습

def train_payment_model(
    transactions,
    n_clusters=5,
    max_train_rows=MAX_TRAIN_ROWS,
    training_data="db"
):

    if n_clusters < 2:

        raise ValueError(
            "군집 수는 2개 이상이어야 합니다."
        )

    if min(
        len(transactions),
        max_train_rows
    ) <= n_clusters:

        raise ValueError("학습 거래 수 부족")

    # 산업별 결제금액 기준값 재설정

    all_features = build_payment_features(
        transactions
    )

    industry_medians = (
        all_features.groupby("industry")[
            "payment_amount"
        ].median().astype(float).to_dict()
    )

    global_median = float(
        all_features["payment_amount"].median()
    )

    sample = all_features.sample(

        n=min(
            max_train_rows,
            len(all_features)
        ),

        random_state=RANDOM_STATE
    )

    features = add_relative_amount_features(
        sample,
        industry_medians,
        global_median
    )

    preprocessor = create_payment_preprocessor_b()

    X = preprocessor.fit_transform(
        features[PAYMENT_FEATURES_B]
    )

    if not np.isfinite(X).all():

        raise ValueError("유효하지 않은 학습 데이터")

    if len(np.unique(X, axis=0)) < n_clusters:

        raise ValueError("서로 다른 학습 표본 부족")

    model = KMeans(
        n_clusters=n_clusters,
        n_init=10,
        random_state=RANDOM_STATE
    )

    pca = PCA(
        n_components=2,
        svd_solver="full"
    )

    with threadpool_limits(limits=CPU_THREADS):

        model.fit(X)
        pca.fit(X)

    if len(np.unique(model.labels_)) != n_clusters:

        raise ValueError("요청한 군집 수 형성 실패")

    if not np.isfinite(model.cluster_centers_).all():

        raise ValueError("유효하지 않은 군집 중심")

    if not np.isfinite(pca.components_).all():

        raise ValueError("유효하지 않은 PCA")

    return {

        "model_version": "B",

        "algorithm": "K-Means",

        "n_clusters": n_clusters,

        "model": model,

        "preprocessor": preprocessor,

        "pca": pca,

        "feature_columns": PAYMENT_FEATURES_B,

        "encoded_features": (
            preprocessor.get_feature_names_out()
            .tolist()
        ),

        "feature_weights": FEATURE_WEIGHTS_B,

        "category_values": CATEGORY_VALUES,

        "industry_amount_medians": industry_medians,

        "global_amount_median": global_median,

        "cluster_names": {
            i: f"군집 {i}"
            for i in range(n_clusters)
        },

        "sklearn_version": sklearn.__version__,

        "training_data": training_data
    }


# 교차 분석용 카드사 정보 생성

def add_issuer_features(frame):

    result = frame.copy()

    result["issuer_group"] = normalize_label(
        result["card_issuer"]
    )

    issuer_key = (
        result["issuer_group"]
        .str.replace(r"[\\s_-]+", "", regex=True)
    )

    result["issuer_known"] = (
        issuer_key.notna().astype(int)
    )

    result["is_woori_card"] = (
        issuer_key.isin(WOORI_ALIASES)
        .astype(int)
    )

    return result


# 행별 비중 계산

def row_share(counts):

    return counts.div(
        counts.sum(axis=1).replace(0, np.nan),
        axis=0
    )


# 결제 패턴 군집 기반 비즈니스 인사이트

def summarize_payment_insights(clustered):

    frame = add_issuer_features(clustered)

    profiles = summarize_relative_clusters(frame)

    industry = (
        frame["industry"]
        .astype("string")
        .fillna("UNKNOWN")
    )

    industry_counts = pd.crosstab(
        industry,
        frame["cluster"]
    )

    issuer_counts = pd.crosstab(
        frame["cluster"],
        frame["issuer_group"]
    )

    cluster_woori = summarize_woori_by_group(
        frame,
        ["cluster"]
    )

    industry_woori = summarize_woori_by_group(
        frame,
        ["industry"]
    )

    cross_woori = summarize_woori_by_group(
        frame,
        ["industry", "cluster"]
    )

    cross_woori["industry_woori_share"] = (
        cross_woori.index
        .get_level_values("industry")
        .map(industry_woori["woori_share"])
    )

    cross_woori["industry_woori_lift"] = (

        cross_woori["woori_share"]

        / cross_woori[
            "industry_woori_share"
        ].replace(0, np.nan)
    )

    cross_woori["sufficient_sample"] = (
        cross_woori["known_issuer_count"].ge(30)
    )

    # 간편결제 브랜드

    easy_rows = frame.loc[
        frame["method_group"].eq("EASY_PAY")
    ].copy()

    easy_rows["provider_group"] = normalize_label(
        easy_rows["easy_pay_provider"]
    )

    provider_counts = pd.crosstab(
        easy_rows["cluster"],
        easy_rows["provider_group"]
    )

    provider_coverage = (
        easy_rows.groupby("cluster")["provider_group"]
        .apply(lambda x: x.notna().mean())
    )

    # 결제 시간대

    hourly_counts = pd.crosstab(
        frame["cluster"],
        frame["payment_hour"]
    ).reindex(
        columns=range(24),
        fill_value=0
    )

    return {

        "cluster_profiles": profiles,

        "industry_cluster_counts": industry_counts,

        "industry_cluster_share": row_share(
            industry_counts
        ),

        "cluster_industry_share": row_share(
            industry_counts.T
        ),

        "cluster_issuer_counts": issuer_counts,

        "cluster_issuer_share": row_share(
            issuer_counts
        ),

        "cluster_woori_summary": cluster_woori,

        "industry_woori_summary": industry_woori,

        "industry_cluster_woori": cross_woori,

        "provider_counts": provider_counts,

        "provider_share": row_share(
            provider_counts
        ),

        "provider_coverage": provider_coverage,

        "hourly_counts": hourly_counts,

        "hourly_share": row_share(
            hourly_counts
        )
    }


# 연관규칙 후보 선정

def filter_payment_rules(rules):

    selected = rules.loc[

        rules["support"].ge(MIN_SUPPORT)

        & rules["condition_count"].ge(
            MIN_CONDITION_COUNT
        )

        & rules["joint_count"].ge(
            MIN_JOINT_COUNT
        )

        & (

            rules["lift"].ge(
                MIN_POSITIVE_LIFT
            )

            | rules["lift"].le(
                MAX_NEGATIVE_LIFT
            )
        )

    ].copy()

    selected["strength"] = np.abs(
        np.log(selected["lift"])
    )

    return selected.sort_values(
        ["strength", "support"],
        ascending=False
    ).reset_index(drop=True)


# 실제 DB 거래 데이터에서 연관규칙 탐색

def discover_payment_rules(
    transactions,
    max_rows=50000
):

    if transactions.empty:

        return pd.DataFrame(
            columns=RULE_RESULT_COLUMNS
        )

    sample = transactions.sample(

        n=min(max_rows, len(transactions)),

        random_state=RANDOM_STATE
    )

    features = build_payment_features(sample)

    association_features = (
        build_association_features(features)
    )

    rules = mine_payment_rules(
        association_features
    )

    return filter_payment_rules(rules)
