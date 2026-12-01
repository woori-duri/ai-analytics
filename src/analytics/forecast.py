# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 정보계 결제 모델을 학습·평가·저장하고 검증된 공공데이터 모델도 추론에 재사용한다.
"""수동 배치 예측 학습 및 저장 모델 추론."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

from analytics.db import connect


ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"
METRICS = ("GROSS_SALES", "TRANSACTION_COUNT")
TARGETS = {"GROSS_SALES": "gross_sales", "TRANSACTION_COUNT": "transaction_count"}
FEATURES = [
    "weekday", "month", "is_weekend",
    "gross_sales_lag1", "gross_sales_lag7", "gross_sales_mean7", "gross_sales_std7",
    "transaction_count_lag1", "transaction_count_lag7",
    "transaction_count_mean7", "transaction_count_std7",
]
SEED = 42


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 개인·계좌 정보 없이 정보계 결제의 학습 필요 열만 조회한다.
def load_payments():
    with connect() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT payment_record_id, payment_date, payment_amount,
                       industry, platform_id, loaded_at
                FROM bank_analytics_db.analytics_payment
                ORDER BY payment_date, payment_record_id
            """)
            rows = cursor.fetchall()
    if not rows:
        raise ValueError("정보계 결제 데이터가 없습니다")
    frame = pd.DataFrame(rows)
    frame["payment_date"] = pd.to_datetime(frame["payment_date"])
    frame["payment_amount"] = pd.to_numeric(frame["payment_amount"], errors="coerce")
    return frame


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 전체 관측일과 미확인 날짜를 구분해 분석 단위별 일간 결제를 구성한다.
def daily_payments(frame, unit_type="ALL", unit_id=None):
    dates = pd.date_range(frame.payment_date.min(), frame.payment_date.max(), freq="D")
    observed = set(frame.payment_date)
    if unit_type == "INDUSTRY":
        selected = frame.loc[frame.industry == unit_id]
    elif unit_type == "PLATFORM":
        selected = frame.loc[frame.platform_id == unit_id]
    elif unit_type == "ALL":
        selected = frame
    else:
        raise ValueError("지원하지 않는 분석 단위입니다")
    grouped = selected.groupby("payment_date").agg(
        gross_sales=("payment_amount", "sum"),
        transaction_count=("payment_record_id", "count"),
    ).reindex(dates)
    # 다른 분석 단위의 거래가 관측된 날에만 이 단위의 무거래를 0으로 취급한다.
    known = grouped.index.isin(observed)
    grouped.loc[known, ["gross_sales", "transaction_count"]] = (
        grouped.loc[known, ["gross_sales", "transaction_count"]].fillna(0)
    )
    grouped["observed"] = known
    return grouped


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 예측일 직전 7일만 사용해 달력·시차·변동성 특성을 만든다.
def feature_row(day, history):
    previous = pd.date_range(day - pd.Timedelta(days=7),
                             day - pd.Timedelta(days=1), freq="D")
    if not all(d in history.index for d in previous):
        return None
    window = history.loc[previous, ["gross_sales", "transaction_count"]]
    if window.isna().any().any():
        return None
    result = {"weekday": day.weekday(), "month": day.month,
              "is_weekend": int(day.weekday() >= 5)}
    for name in ("gross_sales", "transaction_count"):
        values = window[name].astype(float)
        result[f"{name}_lag1"] = float(values.iloc[-1])
        result[f"{name}_lag7"] = float(values.iloc[0])
        result[f"{name}_mean7"] = float(values.mean())
        result[f"{name}_std7"] = float(values.std(ddof=0))
    return result


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 관측된 목표일과 완전한 과거 7일이 있는 표본만 학습에 사용한다.
def training_rows(daily, metric):
    target = TARGETS[metric]
    rows, dates, labels = [], [], []
    for day in daily.index:
        if pd.isna(daily.at[day, target]):
            continue
        features = feature_row(day, daily)
        if features is not None:
            rows.append(features)
            dates.append(day)
            labels.append(float(daily.at[day, target]))
    return pd.DataFrame(rows, index=pd.DatetimeIndex(dates), columns=FEATURES), pd.Series(
        labels, index=pd.DatetimeIndex(dates), dtype=float)


def candidates():
    return {
        "BASELINE_7D": None,
        "LINEAR_REGRESSION": LinearRegression(),
        "RANDOM_FOREST": RandomForestRegressor(
            n_estimators=40, max_depth=5, min_samples_leaf=3, n_jobs=1,
            random_state=SEED),
        "XGBOOST": XGBRegressor(
            n_estimators=45, max_depth=3, learning_rate=0.08,
            subsample=0.9, n_jobs=1, random_state=SEED, objective="reg:squarederror"),
        "LIGHTGBM": LGBMRegressor(
            n_estimators=45, num_leaves=7, max_depth=3, min_child_samples=8,
            learning_rate=0.08, n_jobs=1, random_state=SEED, verbosity=-1),
    }


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 목표 변수와 보조 변수 모두 미래 실제값 대신 예측값으로 갱신한다.
def recursive_forecast(model, history, origin, horizon, metric):
    working = history.loc[:origin, ["gross_sales", "transaction_count"]].astype(float).copy()
    target = TARGETS[metric]
    auxiliary = "transaction_count" if target == "gross_sales" else "gross_sales"
    result = []
    for step in range(1, horizon + 1):
        day = origin + pd.Timedelta(days=step)
        features = feature_row(day, working)
        if features is None:
            return None
        predicted = (features[f"{target}_mean7"] if model is None else
                     float(model.predict(pd.DataFrame([features], columns=FEATURES))[0]))
        predicted = max(0.0, predicted)
        result.append({"date": day.date().isoformat(), "predicted_value": predicted})
        working.loc[day, target] = predicted
        working.loc[day, auxiliary] = max(0.0, features[f"{auxiliary}_mean7"])
    return result


def scores(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if len(actual) == 0:
        return None
    errors = actual - predicted
    denominator = float(np.abs(actual).sum())
    return {"mae": float(np.abs(errors).mean()),
            "rmse": float(np.sqrt(np.mean(errors ** 2))),
            "wape": float(np.abs(errors).sum() / denominator * 100)
            if denominator else None, "observations": int(len(actual))}


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 동일한 과거 기준점에서 7일·30일 다단계 예측을 재현해 평가한다.
def backtest(model, daily, metric, first_day, last_day, horizon):
    target = TARGETS[metric]
    stride = 7 if horizon == 7 else 14
    actuals, predictions, points, origins = [], [], [], []
    origin = first_day - pd.Timedelta(days=1)
    while origin + pd.Timedelta(days=horizon) <= last_day:
        forecast = recursive_forecast(model, daily, origin, horizon, metric)
        if forecast is not None:
            origins.append(origin.date().isoformat())
            for item in forecast:
                day = pd.Timestamp(item["date"])
                actual = daily.at[day, target]
                if pd.notna(actual):
                    actuals.append(float(actual))
                    predictions.append(item["predicted_value"])
                    points.append({"origin": origin.date().isoformat(), "date": item["date"],
                                   "metric": metric, "horizon_days": horizon,
                                   "actual": float(actual),
                                   "predicted": item["predicted_value"]})
        origin += pd.Timedelta(days=stride)
    result = scores(actuals, predictions)
    if result is not None:
        result["origins"] = origins
    return result, points


def model_path(unit_type, unit_id, metric, horizon):
    key = f"{unit_type}:{unit_id or 'ALL'}:{metric}:{horizon}"
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    return ARTIFACTS / "models" / f"{digest}.joblib"


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 시간순 검증 MAE로 모델을 고르고 독립 테스트 후 전체 관측 자료로 재학습한다.
def train_unit(daily, unit_type, unit_id, metric):
    features, target = training_rows(daily, metric)
    if len(features) < 100 or daily["observed"].sum() < 150:
        return {"status": "INSUFFICIENT_DATA", "reason": "완전한 학습 표본 또는 관측일 부족"}
    first = daily.index.min()
    train_end = daily.index.max() - pd.Timedelta(days=90)
    validation_end = daily.index.max() - pd.Timedelta(days=45)
    train_mask = features.index <= train_end
    refit_mask = features.index <= validation_end
    if train_mask.sum() < 45 or refit_mask.sum() < 90:
        return {"status": "INSUFFICIENT_DATA", "reason": "시간순 학습·검증 표본 부족"}
    reports, selected, points = {}, {}, []
    model_settings = {}
    for name, model in candidates().items():
        model_settings[name] = ({"window_days": 7} if model is None else model.get_params())
        if model is not None:
            model.fit(features.loc[train_mask], target.loc[train_mask])
        reports[name] = {}
        for horizon in (7, 30):
            result, rows = backtest(model, daily, metric, train_end + pd.Timedelta(days=1),
                                    validation_end, horizon)
            reports[name][str(horizon)] = result
            points.extend({"model": name, "split": "validation", **row} for row in rows)
    for horizon in (7, 30):
        valid = [(name, result[str(horizon)]) for name, result in reports.items()
                 if result[str(horizon)] is not None]
        if not valid:
            selected[str(horizon)] = {"status": "INSUFFICIENT_DATA",
                                       "reason": "검증 가능한 과거 기준점 없음"}
            continue
        winner = min(valid, key=lambda pair: (pair[1]["mae"], pair[0]))[0]
        model = candidates()[winner]
        if model is not None:
            model.fit(features.loc[refit_mask], target.loc[refit_mask])
        test, test_points = backtest(model, daily, metric,
                                     validation_end + pd.Timedelta(days=1),
                                     daily.index.max(), horizon)
        points.extend({"model": winner, "split": "test", **row} for row in test_points)
        if model is not None:
            model.fit(features, target)
        path = model_path(unit_type, unit_id, metric, horizon)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"name": winner, "model": model}, path)
        selected[str(horizon)] = {
            "status": "READY", "model": winner, "validation": reports[winner][str(horizon)],
            "test": test, "model_file": str(path.relative_to(ARTIFACTS)),
            "selection_reason": "동일 검증 구간 다단계 예측 MAE 최소",
        }
    return {"status": "READY", "feature_rows": len(features), "feature_names": FEATURES,
            "train_end": train_end.date().isoformat(),
            "validation_end": validation_end.date().isoformat(),
            "test_end": daily.index.max().date().isoformat(),
            "models": reports, "model_settings": model_settings,
            "selected": selected, "evaluation_points": points}


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 저장된 내부 또는 공공데이터 선정 모델로 학습 없이 미래 일별 값을 반환한다.
def predict_saved(metadata, frame, unit_type, unit_id, metric, horizon):
    key = f"{unit_type}:{unit_id or 'ALL'}"
    report = metadata["units"].get(key, {}).get("metrics", {}).get(metric)
    chosen = report and report.get("selected", {}).get(str(horizon))
    if not chosen or chosen.get("status") != "READY":
        raise ValueError("해당 분석 단위와 기간의 학습된 모델이 없습니다")
    if (frame.payment_date.max().date().isoformat() != metadata["training_end_date"] or
            frame.loaded_at.max().isoformat() + "Z" != metadata["data_as_of"]):
        raise ValueError("정보계 결제 데이터가 변경되어 재학습이 필요합니다")
    daily = daily_payments(frame, unit_type, unit_id)
    if daily.loc[daily.index.max() - pd.Timedelta(days=6):, "observed"].sum() != 7:
        raise ValueError("최근 7일의 수집 완료 여부를 확인할 수 없습니다")
    if unit_type == "ALL":
        from analytics.public_fusion import predict_fusion
        try:
            external = predict_fusion(metadata, frame, metric, horizon)
            if external is not None:
                return external
        except (OSError, ValueError, KeyError):
            pass
    saved = joblib.load(ARTIFACTS / chosen["model_file"])
    items = recursive_forecast(saved["model"], daily, daily.index.max(), horizon, metric)
    if items is None:
        raise ValueError("최근 관측 자료가 부족합니다")
    if metric == "TRANSACTION_COUNT":
        for item in items:
            item["predicted_value"] = int(round(item["predicted_value"]))
    return {"metric": metric, "model_version": metadata["model_version"],
            "training_end_date": metadata["training_end_date"],
            "items": [{**item, "lower_bound": None, "upper_bound": None} for item in items],
            "data_as_of": metadata["data_as_of"]}


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8")


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: DB 학습 자료와 실험 결과를 재현 가능한 로컬 산출물로 저장한다.
def train_all():
    frame = load_payments()
    if frame.payment_record_id.duplicated().any() or frame.payment_amount.isna().any():
        raise ValueError("결제 식별자 중복 또는 금액 결측으로 학습을 중단합니다")
    if (frame.payment_amount < 0).any():
        raise ValueError("음수 결제금액의 의미가 확인되지 않아 학습을 중단합니다")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    metadata = {
        "model_version": f"forecast-{stamp}", "trained_at": datetime.now(timezone.utc).isoformat(),
        "training_start_date": frame.payment_date.min().date().isoformat(),
        "training_end_date": frame.payment_date.max().date().isoformat(),
        "data_as_of": frame.loaded_at.max().isoformat() + "Z",
        "source": "bank_analytics_db.analytics_payment",
        "sample_scope": "테스트용 가상 거래 데이터",
        "external_data_used": False,
        "feature_policy": "과거 관측일과 예측된 값만 lag 및 rolling 입력에 사용; 미확인 날짜는 0으로 대체하지 않음",
        "external_comparison": {"status": "NOT_RUN",
                                "reason": "공공데이터 인증키와 신뢰 가능한 거래 지역 매핑 부재"},
        "excluded_features": {
            "rolling_30d": "미확인 날짜가 최근 30일에 포함되어 추론 불가",
            "holiday": "공식 공휴일 API 인증키 부재",
            "temperature_precipitation": "거래 지역 결합 기준 및 예보 범위 부재",
        },
        "units": {},
    }
    missing = sorted(set(pd.date_range(frame.payment_date.min(), frame.payment_date.max()))
                     - set(frame.payment_date))
    overall_daily = daily_payments(frame)
    eda = {
        "raw_rows": len(frame), "processed_rows": len(frame),
        "unique_payments": int(frame.payment_record_id.nunique()),
        "date_start": metadata["training_start_date"], "date_end": metadata["training_end_date"],
        "observed_days": int(frame.payment_date.nunique()),
        "unclassified_days": [day.date().isoformat() for day in missing],
        "missing": {name: int(frame[name].isna().sum()) for name in frame.columns},
        "dtypes": {name: str(frame[name].dtype) for name in frame.columns},
        "amount": {"min": float(frame.payment_amount.min()),
                   "median": float(frame.payment_amount.median()),
                   "mean": float(frame.payment_amount.mean()),
                   "p99": float(frame.payment_amount.quantile(0.99)),
                   "above_p99_count": int((frame.payment_amount >
                                           frame.payment_amount.quantile(0.99)).sum()),
                   "max": float(frame.payment_amount.max())},
        "daily_gross_sales_std": float(overall_daily.gross_sales.std()),
        "daily_transaction_count_std": float(overall_daily.transaction_count.std()),
        "industry_transactions": {str(k): int(v) for k, v in
                                  frame.industry.value_counts().items()},
        "platform_transactions": {str(k): int(v) for k, v in
                                  frame.platform_id.value_counts().items()},
        "industry_count": int(frame.industry.nunique()),
        "platform_count": int(frame.platform_id.nunique()),
        "outlier_policy": "고액 거래를 자동 제거하지 않음",
        "removed_rows": 0,
    }
    save_json(ARTIFACTS / "eda" / "summary.json", eda)
    eval_rows, future_rows = [], []
    units = [("ALL", None)]
    units += [("INDUSTRY", value) for value in sorted(frame.industry.dropna().unique())]
    units += [("PLATFORM", value) for value in sorted(frame.platform_id.dropna().unique())]
    for unit_type, unit_id in units:
        daily = daily_payments(frame, unit_type, unit_id)
        key = f"{unit_type}:{unit_id or 'ALL'}"
        entry = {"unit_type": unit_type, "unit_id": unit_id,
                 "transactions": int(daily.transaction_count.sum()),
                 "observed_days": int(daily.observed.sum()), "metrics": {}}
        for metric in METRICS:
            result = train_unit(daily, unit_type, unit_id, metric)
            eval_rows.extend({"unit_type": unit_type, "unit_id": unit_id,
                              **row} for row in result.pop("evaluation_points", []))
            entry["metrics"][metric] = result
        metadata["units"][key] = entry
    save_json(ARTIFACTS / "models" / "metadata.json", metadata)
    if eval_rows:
        (ARTIFACTS / "evaluation").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(eval_rows).to_csv(ARTIFACTS / "evaluation" / "backtests.csv",
                                       index=False, encoding="utf-8-sig")
    for unit_type, unit_id in units:
        for metric in METRICS:
            for horizon in (7, 30):
                try:
                    result = predict_saved(metadata, frame, unit_type, unit_id, metric, horizon)
                    future_rows.extend({"unit_type": unit_type, "unit_id": unit_id,
                                        "metric": metric, "horizon_days": horizon,
                                        **item} for item in result["items"])
                except ValueError:
                    continue
    save_json(ARTIFACTS / "predictions" / "future.json", future_rows)
    return metadata, eda, frame
