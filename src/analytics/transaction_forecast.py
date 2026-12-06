"""우리두리정산: 플랫폼 ID에 독립적인 통합 결제 예측.
학습은 Notebook에서만 실행. API 서버에서는 load_forecast_bundle + forecast_payments 사용.
입력 날짜는 한국시간 기준 timezone-naive 일자. 실제 거래 수집이 완료된 날짜만 전달.
"""
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

TARGET_COLUMNS = ["gross_sales", "transaction_count"]
TARGET_LABELS = {t: "y_" + t for t in TARGET_COLUMNS}
FORECAST_HORIZONS = [7, 30]
LAG_DAYS = [1, 7, 14, 28]
MEAN_WINDOWS = [7, 14, 28]
STD_WINDOWS = [7, 28]
LEVELS = ["total", "industry", "platform"]
INDUSTRIES = ["AIR", "ACC", "PHM", "PRF", "TRV", "DLV", "ALL"]
RANDOM_STATE = 42
CPU_THREADS = 2
MODEL_PARAMS = dict(loss="squared_error", learning_rate=0.08, max_iter=80,
                    max_leaf_nodes=15, min_samples_leaf=30,
                    l2_regularization=1.0, early_stopping=False, random_state=42)
SCHEMA_VERSION = "global-c-v1"

HISTORY_FEATURE_COLUMNS = [f"{t}_{suffix}" for t in TARGET_COLUMNS for suffix in
    ([f"lag_{d}" for d in LAG_DAYS] + [f"rolling_mean_{d}" for d in MEAN_WINDOWS]
    + [f"rolling_std_{d}" for d in STD_WINDOWS] + ["growth_7", "previous_7_zero"])]
WEATHER_SOURCE_COLUMNS = [
    "avg_temp",
    "min_temp",
    "max_temp",
    "avg_wind_speed",
    "rain_reported_share",
    "rainfall_missing_share",
    "temperature_range",
    "is_hot",
    "is_cold"
]
WEATHER_ROLLING_COLUMNS = [
    "avg_temp",
    "avg_wind_speed",
    "rain_reported_share",
    "rainfall_missing_share",
    "is_hot",
    "is_cold"
]
CALENDAR_FEATURE_COLUMNS = [
    "lead_day",
    "target_weekday",
    "target_month",
    "target_day",
    "target_is_weekend"
]
HOLIDAY_FEATURE_COLUMNS = [
    "target_is_holiday"
]
ARCHIVE_MODEL = "gfs_global"
FORECAST_LOCATIONS = {
    "서울": (37.5714, 126.9658),
    "부산": (35.1047, 129.0320),
    "대전": (36.3720, 127.3721),
    "광주": (35.1729, 126.8916),
    "제주": (33.5141, 126.5297)
}
FUTURE_WEATHER_VALUES = ["forecast_min_temp", "forecast_max_temp", "forecast_wet_share"]
FUTURE_WEATHER_COLUMNS = FUTURE_WEATHER_VALUES + ["forecast_available"]
WEATHER_FEATURE_COLUMNS = ([f"weather_last_{c}" for c in WEATHER_SOURCE_COLUMNS]
                           + [f"weather_mean_7_{c}" for c in WEATHER_ROLLING_COLUMNS])
BASE_FEATURES = HISTORY_FEATURE_COLUMNS + CALENDAR_FEATURE_COLUMNS + HOLIDAY_FEATURE_COLUMNS + WEATHER_FEATURE_COLUMNS + FUTURE_WEATHER_COLUMNS
GLOBAL_FEATURES = BASE_FEATURES + ["history_bucket"] + [f"level_{v}" for v in LEVELS] + [f"industry_{v}" for v in INDUSTRIES] + ["industry_OTHER"]

# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 확인된 정보계 일별 집계와 기존 학습 거래 입력에서 예측 계열을 구성한다.
def build_daily_panel(frame, start_date, end_date, *, observed_daily=None):
    from analytics import transaction_preprocessing as prep

    calendar = pd.date_range(start_date, end_date, freq="D")
    if observed_daily is None:
        platform_daily = prep.aggregate_transactions(
            frame, start_date=start_date, end_date=end_date, period="daily",
            group_cols=["industry", "platform_id"],
        ).rename(columns={"period_date": "date"})
    else:
        platform_daily = observed_daily.loc[observed_daily["date"].between(calendar[0], calendar[-1])]

    platform_frames = []

    for (industry, platform_id), group in (
        platform_daily.groupby(
            ["industry", "platform_id"]
        )
    ):

        daily = group.set_index("date")[TARGET_COLUMNS]
        if observed_daily is None:
            daily = daily.reindex(calendar, fill_value=0)

        daily.index.name = "date"

        daily = daily.reset_index()

        daily["series_id"] = f"PLATFORM:{industry}:{platform_id}"
        daily["level"] = "platform"
        daily["industry"] = industry
        daily["platform_id"] = platform_id

        platform_frames.append(daily)

    if not platform_frames and observed_daily is not None:
        return pd.DataFrame(columns=["series_id", "level", "industry", "platform_id", "date", *TARGET_COLUMNS])

    platform_panel = pd.concat(
        platform_frames,
        ignore_index=True
    )

    # 산업별 집계
    industry_panel = (
        platform_panel.groupby(
            ["industry", "date"],
            as_index=False
        )[TARGET_COLUMNS]
        .sum()
    )

    industry_panel["series_id"] = (
        "INDUSTRY:" + industry_panel["industry"]
    )

    industry_panel["level"] = "industry"
    industry_panel["platform_id"] = "ALL"

    # 전체 거래 집계
    total_panel = (
        platform_panel.groupby(
            "date",
            as_index=False
        )[TARGET_COLUMNS]
        .sum()
    )

    total_panel["series_id"] = "TOTAL"
    total_panel["level"] = "total"
    total_panel["industry"] = "ALL"
    total_panel["platform_id"] = "ALL"

    # 모든 예측 단위 통합
    panel = pd.concat(
        [
            total_panel,
            industry_panel,
            platform_panel
        ],
        ignore_index=True
    )

    panel = panel[[
        "series_id",
        "level",
        "industry",
        "platform_id",
        "date",
        "gross_sales",
        "transaction_count"
    ]]

    return panel.sort_values(
        ["series_id", "date"]
    ).reset_index(drop=True)

def build_history_features(panel):

    result = panel.sort_values(
        ["series_id", "date"]
    ).reset_index(drop=True).copy()

    feature_columns = []

    for target in TARGET_COLUMNS:

        grouped = result.groupby(
            "series_id",
            sort=False
        )[target]

        # 예측 기준일을 기준으로 과거 실적 생성
        for lag in LAG_DAYS:

            col = f"{target}_lag_{lag}"

            result[col] = grouped.shift(lag - 1)

            feature_columns.append(col)

        # 이동평균
        for window in MEAN_WINDOWS:

            col = f"{target}_rolling_mean_{window}"

            result[col] = grouped.transform(
                lambda x: x.rolling(
                    window,
                    min_periods=window
                ).mean()
            )

            feature_columns.append(col)

        # 이동 표준편차
        for window in STD_WINDOWS:

            col = f"{target}_rolling_std_{window}"

            result[col] = grouped.transform(
                lambda x: x.rolling(
                    window,
                    min_periods=window
                ).std()
            )

            feature_columns.append(col)

        # 최근 7일과 직전 7일 비교
        recent_mean = result[
            f"{target}_rolling_mean_7"
        ]

        previous_mean = grouped.transform(
            lambda x: x.shift(7).rolling(
                7,
                min_periods=7
            ).mean()
        )

        growth_col = f"{target}_growth_7"

        result[growth_col] = (
            (recent_mean - previous_mean)
            / previous_mean.replace(0, np.nan)
        )

        # 직전 7일의 평균이 0인 경우 구분
        zero_col = f"{target}_previous_7_zero"

        result[zero_col] = (
            previous_mean.eq(0)
        ).astype(float).where(previous_mean.notna())

        result.loc[
            previous_mean.eq(0),
            growth_col
        ] = 0.0

        feature_columns.extend([
            growth_col,
            zero_col
        ])

    # 마지막으로 관측한 거래일의 다음 날을 예측 기준일로 설정
    result["origin_date"] = (
        result["date"]
        + pd.Timedelta(days=1)
    )

    result = result.rename(
        columns={"date": "history_date"}
    )

    # 7일 이상 연속 확인된 이력만 사용. 14/28일 특성은 부족하면 NaN.
    result["history_days"] = result.groupby("series_id").cumcount() + 1
    result = result.loc[result["history_days"].ge(7)].reset_index(drop=True)

    return result, feature_columns

def build_weather_features(weather_frame):

    weather = (
        weather_frame
        .sort_values("date")
        .reset_index(drop=True)
        .copy()
    )

    assert weather["date"].is_unique
    assert weather["available_at"].is_monotonic_increasing

    assert weather["date"].diff().dropna().eq(
        pd.Timedelta(days=1)
    ).all()

    feature_columns = []

    # 가장 최근에 확보한 일별 기상정보
    for column in WEATHER_SOURCE_COLUMNS:

        name = f"weather_last_{column}"

        weather[name] = weather[column]

        feature_columns.append(name)

    # 최근 7일간 기상 특성
    for column in WEATHER_ROLLING_COLUMNS:

        name = f"weather_mean_7_{column}"

        weather[name] = (
            weather[column]
            .rolling(7, min_periods=7)
            .mean()
        )

        feature_columns.append(name)

    weather = weather.rename(columns={
        "date": "weather_date",
        "available_at": "weather_available_at"
    })

    return (
        weather[[
            "weather_date",
            "weather_available_at"
        ] + feature_columns],
        feature_columns
    )

def merge_available_weather(history, weather):

    origins = (
        history[["origin_date"]]
        .drop_duplicates()
        .sort_values("origin_date")
    )

    available_weather = pd.merge_asof(
        origins,
        weather.sort_values("weather_available_at"),
        left_on="origin_date",
        right_on="weather_available_at",
        direction="backward",
        allow_exact_matches=True
    )

    result = history.merge(
        available_weather,
        on="origin_date",
        how="left",
        validate="many_to_one"
    )

    return result

def build_forecast_rows(
    origins,
    horizon,
    holiday_dates,
    target_end=None,
    future_weather=None
):

    if horizon not in FORECAST_HORIZONS:
        raise ValueError("지원하지 않는 예측 기간")

    metadata_columns = [
        "series_id",
        "level",
        "industry",
        "platform_id",
        "history_date",
        "origin_date",
        "weather_date",
        "weather_available_at"
    ]

    base = origins[
        metadata_columns
        + HISTORY_FEATURE_COLUMNS
        + WEATHER_FEATURE_COLUMNS
        + ["history_days"]
    ].reset_index(drop=True)

    # 예측 기준일 하나당 horizon개의 예측 대상일 생성
    row_indices = np.repeat(
        np.arange(len(base)),
        horizon
    )

    result = base.iloc[row_indices].reset_index(drop=True)

    result["lead_day"] = np.tile(
        np.arange(1, horizon + 1),
        len(base)
    )

    result["target_date"] = (
        result["origin_date"]
        + pd.to_timedelta(
            result["lead_day"] - 1,
            unit="D"
        )
    )

    # 학습 데이터의 실제 관측 종료일 적용
    if target_end is not None:

        result = result.loc[
            result["target_date"].le(
                pd.Timestamp(target_end)
            )
        ].copy()

    result["target_weekday"] = (
        result["target_date"].dt.dayofweek
    )

    result["target_month"] = (
        result["target_date"].dt.month
    )

    result["target_day"] = (
        result["target_date"].dt.day
    )

    result["target_is_weekend"] = (
        result["target_weekday"].ge(5)
    ).astype(int)

    result["target_is_holiday"] = (
        result["target_date"].isin(
            pd.DatetimeIndex(holiday_dates).normalize()
        )
    ).astype(int)

    if future_weather is None:
        future_weather = pd.DataFrame({"origin_date": pd.Series(dtype="datetime64[ns]"), "target_date": pd.Series(dtype="datetime64[ns]"), **{c: pd.Series(dtype=float) for c in FUTURE_WEATHER_VALUES}})
    keys = ["origin_date", "target_date"]
    result = result.merge(future_weather[keys + FUTURE_WEATHER_VALUES],
                          on=keys, how="left", validate="many_to_one")
    # 8~30일에 예보를 사용하지 않는다. HistGradientBoosting은 NaN을 처리한다.
    result.loc[result["lead_day"].gt(7), FUTURE_WEATHER_VALUES] = np.nan
    result["forecast_available"] = result[FUTURE_WEATHER_VALUES].notna().all(axis=1).astype(int)
    result.loc[result["forecast_available"].eq(0), FUTURE_WEATHER_VALUES] = np.nan
    return result.reset_index(drop=True)


def make_global_matrix(rows, history_bucket=None, drop_weather=None, drop_industry=None):
    """예측 기준일 이전의 평균 실적만으로 양쪽 금액/건수를 정규화.
    ID는 입력하지 않음. 짧은 이력은 동일 규칙으로 해당 특성만 마스킹.
    """
    x = rows[BASE_FEATURES].astype("float32").copy()
    if history_bucket is None:
        days = rows["history_days"].to_numpy() if "history_days" in rows else np.full(len(rows), 28)
        bucket = np.where(days >= 28, 28, np.where(days >= 14, 14, 7))
    else:
        bucket = np.broadcast_to(np.asarray(history_bucket), (len(rows),))
    scales = {}
    for t in TARGET_COLUMNS:
        for suffix in ["lag_28", "rolling_mean_28", "rolling_std_28"]:
            x.loc[bucket < 28, f"{t}_{suffix}"] = np.nan
        for suffix in ["lag_14", "rolling_mean_14", "growth_7", "previous_7_zero"]:
            x.loc[bucket < 14, f"{t}_{suffix}"] = np.nan
        # scale은 알려진 과거 구간 평균의 최댓값. 0/극소 분모 방지.
        scale = np.maximum(x[[f"{t}_rolling_mean_{d}" for d in MEAN_WINDOWS]].max(axis=1).to_numpy(dtype=float), 1.)
        if not np.isfinite(scale).all():
            raise ValueError("최근 7일 실적이 부족합니다.")
        scales[t] = scale
        cols = [c for c in HISTORY_FEATURE_COLUMNS if c.startswith(t + "_") and ("_lag_" in c or "_rolling_" in c)]
        x[cols] = (x[cols].div(scale, axis=0)).astype("float32")
    x["history_bucket"] = bucket.astype("float32") / 28
    for v in LEVELS:
        x[f"level_{v}"] = rows["level"].eq(v).to_numpy(dtype="float32")
    if not rows["level"].isin(LEVELS).all():
        raise ValueError("알 수 없는 분석 단위")
    industry = rows["industry"].fillna("OTHER").astype(str).to_numpy(copy=True)
    if drop_industry is not None:
        industry[np.asarray(drop_industry, dtype=bool) & (industry != "ALL")] = "OTHER"
    for v in INDUSTRIES:
        x[f"industry_{v}"] = (industry == v).astype("float32")
    x["industry_OTHER"] = (~np.isin(industry, INDUSTRIES)).astype("float32")
    if drop_weather is not None:
        mask = np.asarray(drop_weather)
        x.loc[mask == 1, FUTURE_WEATHER_VALUES] = np.nan
        x.loc[mask == 1, "forecast_available"] = 0
        x.loc[mask == 2, WEATHER_FEATURE_COLUMNS] = np.nan
        x.loc[mask == 3, WEATHER_FEATURE_COLUMNS + FUTURE_WEATHER_VALUES] = np.nan
        x.loc[mask == 3, "forecast_available"] = 0
    matrix = x[GLOBAL_FEATURES].to_numpy(dtype=np.float32)
    if np.isinf(matrix).any():
        raise ValueError("무한대 독립변수")
    return matrix, scales


def train_global_models(train_rows, model_params=None):
    """학습 전용. 전체 시계열 공유 모델 2개. 짧은 이력/예보 누락 상황도 학습."""
    params = MODEL_PARAMS if model_params is None else model_params
    # 동일 기준일의 30개 lead에 동일한 이력 마스킹 적용
    keys = train_rows[["series_id", "origin_date"]].drop_duplicates().reset_index(drop=True)
    rng = np.random.default_rng(RANDOM_STATE)
    keys["bucket"] = rng.choice([7, 14, 28], len(keys), p=[.15, .15, .70])
    keys["weather_mask"] = rng.choice([0,1,2,3], len(keys), p=[.85,.08,.04,.03])
    keys["industry_mask"] = rng.random(len(keys)) < .05
    mask = train_rows[["series_id", "origin_date"]].merge(keys, on=["series_id", "origin_date"], how="left", validate="many_to_one", sort=False)
    X, scales = make_global_matrix(train_rows, mask["bucket"], mask["weather_mask"], mask["industry_mask"])
    models = {}
    with threadpool_limits(limits=CPU_THREADS):
        for t in TARGET_COLUMNS:
            y = train_rows[TARGET_LABELS[t]].to_numpy(dtype=float) / scales[t]
            # 완전히 거래가 없는 과거 이력은 모델 학습에서 제외 (무거래 fallback 별도)
            valid = train_rows[f"{t}_rolling_mean_7"].gt(0).to_numpy() | ((mask["bucket"].to_numpy() >= 14) & train_rows[f"{t}_rolling_mean_14"].gt(0).to_numpy()) | ((mask["bucket"].to_numpy() >= 28) & train_rows[f"{t}_rolling_mean_28"].gt(0).to_numpy())
            if not valid.any() or not np.isfinite(y[valid]).all():
                raise ValueError(f"{t} 학습 데이터 부족")
            model = HistGradientBoostingRegressor(**params)
            model.fit(X[valid], y[valid])
            models[t] = model
    return {"schema_version": SCHEMA_VERSION, "models": models, "feature_columns": GLOBAL_FEATURES.copy(), "model_type": "Global-C", "sklearn_version": sklearn.__version__, "model_params": dict(params)}


def load_forecast_bundle(path):
    # 신뢰할 수 있는 자체 생성 joblib만 읽을 것.
    bundle = joblib.load(path)
    if bundle.get("schema_version") != SCHEMA_VERSION or bundle.get("feature_columns") != GLOBAL_FEATURES:
        raise ValueError("모델 및 전처리 버전 불일치")
    if bundle["sklearn_version"] != sklearn.__version__:
        raise RuntimeError(f"scikit-learn {bundle['sklearn_version']} 버전 필요 (현재 {sklearn.__version__})")
    if set(bundle["models"]) != set(TARGET_COLUMNS):
        raise ValueError("통합 모델 2개 필요")
    return bundle


def predict_global_rows(bundle, rows):
    if bundle.get("feature_columns") != GLOBAL_FEATURES:
        raise ValueError("독립변수 순서 불일치")
    X, scales = make_global_matrix(rows)
    result = rows[["series_id","level","industry","platform_id","origin_date","target_date","lead_day","forecast_available"]].copy()
    with threadpool_limits(limits=CPU_THREADS):
        for t in TARGET_COLUMNS:
            values = np.maximum(bundle["models"][t].predict(X), 0) * scales[t]
            days = rows["history_days"].to_numpy() if "history_days" in rows else np.full(len(rows),28)
            active = rows[f"{t}_rolling_mean_7"].gt(0).to_numpy() | ((days>=14)&rows[f"{t}_rolling_mean_14"].gt(0).to_numpy()) | ((days>=28)&rows[f"{t}_rolling_mean_28"].gt(0).to_numpy())
            result[f"predicted_{t}"] = np.where(active, values, 0.)
            result[f"{t}_method"] = np.where(active, "Global-C", "no_recent_activity")
    result["model_type"] = "Global-C"
    return result


def forecast_payments(bundle, panel, observed_weather, future_weather, origin_date, horizon, holiday_dates, holiday_coverage_end):
    """DB와 CSV 모두 동일. panel은 확인된 실제 수집 범위의 일별 집계.
    각 시계열은 서로 다른 시작일/ID 가능. 7일 미만은 해당 단위 예측 불가.
    """
    origin = pd.Timestamp(origin_date).normalize()
    if horizon not in FORECAST_HORIZONS:
        raise ValueError("7일 또는 30일만 지원")
    if origin + pd.Timedelta(days=horizon-1) > pd.Timestamp(holiday_coverage_end):
        raise ValueError("공휴일 정보 확보 범위 부족")
    p = panel.loc[panel["date"].lt(origin) & panel["date"].ge(origin-pd.Timedelta(days=28))].copy()
    if p.empty or p.duplicated(["series_id","date"]).any():
        raise ValueError("일별 거래 데이터 부족 또는 중복")
    if p[TARGET_COLUMNS].isna().any().any() or (p[TARGET_COLUMNS]<0).any().any():
        raise ValueError("거래 실적 결측 또는 음수")
    # 신규 플랫폼도 ID를 저장 모델과 매칭하지 않음. 각 단위의 연속 수집일만 사용.
    eligible = []
    for sid, group in p.groupby("series_id", sort=False):
        dates = pd.DatetimeIndex(group["date"].sort_values())
        if len(dates)>=7 and dates[-1]==origin-pd.Timedelta(days=1) and dates.equals(pd.date_range(dates[0],dates[-1],freq="D")):
            eligible.append(sid)
    if not eligible:
        raise ValueError("연속 7일 이상 확인된 최근 거래 이력이 필요합니다. 미수집일을 0으로 채우지 마세요.")
    history, _ = build_history_features(p.loc[p["series_id"].isin(eligible)])
    history = history.loc[history["origin_date"].eq(origin)].copy()
    if observed_weather is None or observed_weather.empty:
        origins = history.assign(weather_date=pd.NaT, weather_available_at=pd.NaT, **{c:np.nan for c in WEATHER_FEATURE_COLUMNS})
    else:
        wf, _ = build_weather_features(observed_weather)
        origins = merge_available_weather(history,wf)
        stale = origins["weather_available_at"].isna() | ((origin-origins["weather_date"]).dt.days>3)
        origins.loc[stale, WEATHER_FEATURE_COLUMNS] = np.nan
    if future_weather is not None and "retrieved_at" in future_weather:
        # 실시간 요청 시점 이후 자료 참조 방지; 과거 백테스트에는 현재 예보를 넣지 않음.
        if (pd.to_datetime(future_weather["retrieved_at"]).dt.normalize()>origin).any():
            raise ValueError("예측 기준일보다 나중에 수집한 예보입니다.")
    rows = build_forecast_rows(origins,horizon,holiday_dates,future_weather=future_weather)
    result = predict_global_rows(bundle, rows).sort_values(["series_id","target_date"]).reset_index(drop=True)
    result.attrs["excluded_series"] = sorted(set(panel["series_id"])-set(eligible))
    result.attrs["weather_observation_available"] = bool(origins[WEATHER_FEATURE_COLUMNS].notna().any().any())
    return result

import requests
LIVE_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
GFS_SESSION = requests.Session()
# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 요청 환경에 맞는 타임아웃으로 지역별 GFS 예보를 조회한다.
def get_gfs_future_forecast(origin_date=None, *, timeout=60):
    requested_at = pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None)
    origin = requested_at.normalize() if origin_date is None else pd.Timestamp(origin_date).normalize()
    if origin not in [requested_at.normalize(), requested_at.normalize() + pd.Timedelta(days=1)]:
        raise ValueError("실시간 GFS는 오늘/내일 기준만 지원합니다. 과거 기준일은 과거 예보 사용.")
    targets = pd.date_range(origin, periods=7, freq="D")
    parts = []

    for city, (lat, lon) in FORECAST_LOCATIONS.items():
        response = GFS_SESSION.get(
            LIVE_FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "models": ARCHIVE_MODEL,
                "timezone": "Asia/Seoul",
                "hourly": "temperature_2m,precipitation",
                "forecast_days": 8,
            },
            timeout=timeout,
        )
        response.raise_for_status()
        data = response.json()
        hourly = pd.DataFrame(data["hourly"])
        hourly["time"] = pd.to_datetime(hourly["time"])
        assert hourly["time"].is_unique, f"{city}: 중복 예보 시각"
        hourly["target_date"] = hourly["time"].dt.normalize()
        hourly = hourly.loc[hourly["target_date"].isin(targets)]
        daily = hourly.groupby("target_date").agg(
            forecast_min_temp=("temperature_2m", "min"),
            forecast_max_temp=("temperature_2m", "max"),
            temp_hours=("temperature_2m", "count"),
            rain_hours=("precipitation", "count"),
            precipitation=("precipitation", "sum"),
        ).reindex(targets)
        daily.index.name = "target_date"
        daily["forecast_wet_share"] = daily["precipitation"].gt(0).astype(float)
        complete = daily["temp_hours"].eq(24) & daily["rain_hours"].eq(24)
        daily.loc[~complete, FUTURE_WEATHER_VALUES] = np.nan
        daily["city"] = city
        parts.append(daily.reset_index()[["target_date", "city"] + FUTURE_WEATHER_VALUES])

    details = pd.concat(parts, ignore_index=True)
    assert not details.duplicated(["city", "target_date"]).any()
    details["complete"] = details[FUTURE_WEATHER_VALUES].notna().all(axis=1).astype(int)
    summary = details.groupby("target_date", as_index=False).agg(
        **{c: (c, "mean") for c in FUTURE_WEATHER_VALUES},
        complete=("complete", "sum"),
    )
    summary.loc[summary["complete"].ne(len(FORECAST_LOCATIONS)), FUTURE_WEATHER_VALUES] = np.nan
    summary["origin_date"] = origin
    summary["lead_day"] = (summary["target_date"] - origin).dt.days + 1
    summary["forecast_available"] = summary[FUTURE_WEATHER_VALUES].notna().all(axis=1).astype(int)
    summary["retrieved_at"] = requested_at
    details["origin_date"] = origin
    details["retrieved_at"] = requested_at
    assert len(summary) == 7
    return summary.drop(columns="complete"), details
