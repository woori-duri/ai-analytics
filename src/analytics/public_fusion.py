# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 공식 공휴일·전국 대표 기상과 정보계 결제를 결합해 동일 조건 A/B/C 예측 실험을 수행한다.
"""외부 데이터 결합, 시간순 다단계 검증, 저장 모델 추론."""

import json
from datetime import datetime, timezone

import joblib
import pandas as pd

from analytics.forecast import (ARTIFACTS, FEATURES, METRICS, TARGETS, candidates,
                                daily_payments, feature_row, load_payments, save_json, scores)
from analytics.public_data import CACHE, collect_asos, collect_holidays


EXTERNAL_FEATURES = {
    "A": [],
    "B": ["is_holiday", "is_substitute_holiday"],
    "C": ["is_holiday", "is_substitute_holiday", "temperature_lag2",
          "precipitation_lag2", "rain_ratio_lag2", "temperature_prev3",
          "precipitation_prev3", "rain_ratio_prev3"],
}


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 미래 관측값을 읽지 않고 기준일 이전 기상과 확정 공휴일만 특성에 추가한다.
def fused_feature(day, history, holidays, weather, variant, origin=None):
    base = feature_row(day, history)
    if base is None:
        return None
    if variant in ("B", "C"):
        if day not in holidays.index:
            return None
        base["is_holiday"] = int(holidays.at[day, "is_holiday"])
        base["is_substitute_holiday"] = int(holidays.at[day, "is_substitute_holiday"])
    if variant == "C":
        latest = min(day - pd.Timedelta(days=2), origin - pd.Timedelta(days=1)) if origin else day - pd.Timedelta(days=2)
        dates = pd.date_range(latest - pd.Timedelta(days=2), latest)
        if not all(d in weather.index for d in dates):
            return None
        values = weather.loc[dates, ["mean_temperature", "mean_precipitation",
                                      "rain_station_ratio"]]
        if values.isna().any().any():
            return None
        for source, label in (("mean_temperature", "temperature"),
                              ("mean_precipitation", "precipitation"),
                              ("rain_station_ratio", "rain_ratio")):
            base[f"{label}_lag2"] = float(values.iloc[-1][source])
            base[f"{label}_prev3"] = float(values[source].mean())
    return base


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 세 실험이 동일한 목표 날짜와 시간순 분할을 사용하도록 특성 표본을 맞춘다.
def aligned_training(daily, holidays, weather, metric):
    all_rows = {name: {} for name in EXTERNAL_FEATURES}
    target = TARGETS[metric]
    for day in daily.index:
        if pd.isna(daily.at[day, target]):
            continue
        rows = {name: fused_feature(day, daily, holidays, weather, name)
                for name in EXTERNAL_FEATURES}
        if all(value is not None for value in rows.values()):
            for name, value in rows.items():
                all_rows[name][day] = value
    dates = pd.DatetimeIndex(sorted(all_rows["A"]))
    matrix = {name: pd.DataFrame.from_dict(rows, orient="index").reindex(dates)
              [FEATURES + EXTERNAL_FEATURES[name]]
              for name, rows in all_rows.items()}
    labels = daily.loc[dates, target].astype(float)
    return matrix, labels


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 다단계 예측 동안 미래 실제 거래·기상값을 사용하지 않는다.
def recursive_fused(model, history, origin, horizon, metric, holidays, weather, variant):
    working = history.loc[:origin, ["gross_sales", "transaction_count"]].astype(float).copy()
    target = TARGETS[metric]
    auxiliary = "transaction_count" if target == "gross_sales" else "gross_sales"
    names = FEATURES + EXTERNAL_FEATURES[variant]
    result = []
    for step in range(1, horizon + 1):
        day = origin + pd.Timedelta(days=step)
        features = fused_feature(day, working, holidays, weather, variant, origin)
        if features is None:
            return None
        value = (features[f"{target}_mean7"] if model is None else
                 float(model.predict(pd.DataFrame([features], columns=names))[0]))
        value = max(0.0, value)
        result.append({"date": day.date().isoformat(), "predicted_value": value})
        working.loc[day, target] = value
        working.loc[day, auxiliary] = max(0.0, features[f"{auxiliary}_mean7"])
    return result


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 세 실험의 동일한 기준점과 평가 날짜에서 MAE·RMSE·WAPE를 계산한다.
def backtest_fused(model, daily, metric, first_day, last_day, horizon,
                   holidays, weather, variant):
    target = TARGETS[metric]
    actuals, predicted, points = [], [], []
    origin = first_day - pd.Timedelta(days=1)
    stride = 7 if horizon == 7 else 14
    while origin + pd.Timedelta(days=horizon) <= last_day:
        forecast = recursive_fused(model, daily, origin, horizon, metric,
                                   holidays, weather, variant)
        if forecast is not None:
            for item in forecast:
                day = pd.Timestamp(item["date"])
                actual = daily.at[day, target]
                if pd.notna(actual):
                    actuals.append(float(actual))
                    predicted.append(item["predicted_value"])
                    points.append({"origin": origin.date().isoformat(), "date": item["date"],
                                   "actual": float(actual),
                                   "predicted": item["predicted_value"]})
        origin += pd.Timedelta(days=stride)
    return scores(actuals, predicted), points


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 실제 수집·결합된 외부 데이터로 A/B/C를 재평가하고 우수한 배포 가능 모델만 별도 저장한다.
def train_fusion():
    frame = load_payments()
    start, end = frame.payment_date.min().date(), frame.payment_date.max().date()
    holidays = collect_holidays(start, end + pd.Timedelta(days=30))
    weather, station_rows = collect_asos(start, end)
    holidays = holidays.set_index("date").sort_index()
    weather = weather.set_index("date").sort_index()
    daily = daily_payments(frame)
    joined = daily.join(holidays, how="left").join(weather, how="left")
    joined.to_csv(CACHE / "joined_daily.csv", index_label="date", encoding="utf-8-sig")
    if (holidays.loc[daily.index, "is_holiday"].isna().any() or
            weather.loc[daily.index, "mean_temperature"].isna().any()):
        raise ValueError("공공데이터와 결제일의 결합 범위가 완전하지 않습니다")
    baseline_metadata = json.loads((ARTIFACTS / "models" / "metadata.json").read_text(encoding="utf-8"))
    if (baseline_metadata["training_end_date"] != end.isoformat() or
            baseline_metadata["data_as_of"] != frame.loaded_at.max().isoformat() + "Z"):
        raise ValueError("기존 내부 모델과 DB 기준일이 달라 A/B/C 비교를 중단합니다")
    results, points, selection = [], [], {}
    for metric in METRICS:
        matrix, labels = aligned_training(daily, holidays, weather, metric)
        train_end = daily.index.max() - pd.Timedelta(days=90)
        validation_end = daily.index.max() - pd.Timedelta(days=45)
        train_mask = matrix["A"].index <= train_end
        refit_mask = matrix["A"].index <= validation_end
        if train_mask.sum() < 45 or refit_mask.sum() < 90:
            raise ValueError("공통 학습·검증 표본이 부족합니다")
        for variant in EXTERNAL_FEATURES:
            x = matrix[variant]
            for name, model in candidates().items():
                if model is not None:
                    model.fit(x.loc[train_mask], labels.loc[train_mask])
                for horizon in (7, 30):
                    score, observed = backtest_fused(
                        model, daily, metric, train_end + pd.Timedelta(days=1),
                        validation_end, horizon, holidays, weather, variant)
                    if score is None:
                        continue
                    results.append({"variant": variant, "metric": metric, "model": name,
                                    "horizon_days": horizon, "split": "validation", **score})
                    points.extend({"variant": variant, "metric": metric, "model": name,
                                   "horizon_days": horizon, "split": "validation", **row}
                                  for row in observed)
        for horizon in (7, 30):
            valid = [r for r in results if r["metric"] == metric and
                     r["horizon_days"] == horizon and r["split"] == "validation"]
            winner = min(valid, key=lambda r: (r["mae"], r["variant"], r["model"]))
            variant, name = winner["variant"], winner["model"]
            model = candidates()[name]
            x = matrix[variant]
            if model is not None:
                model.fit(x.loc[refit_mask], labels.loc[refit_mask])
            score, observed = backtest_fused(
                model, daily, metric, validation_end + pd.Timedelta(days=1),
                daily.index.max(), horizon, holidays, weather, variant)
            if score is None:
                raise ValueError("선정 모델의 독립 테스트 표본이 부족합니다")
            results.append({"variant": variant, "metric": metric, "model": name,
                            "horizon_days": horizon, "split": "test", **score})
            points.extend({"variant": variant, "metric": metric, "model": name,
                           "horizon_days": horizon, "split": "test", **row}
                          for row in observed)
            if model is not None:
                model.fit(x, labels)
            path = CACHE / f"model_{metric.lower()}_{horizon}.joblib"
            joblib.dump({"variant": variant, "name": name, "model": model,
                         "features": list(x.columns)}, path)
            selection[f"{metric}:{horizon}"] = {
                "variant": variant, "model": name, "validation": winner,
                "test": score, "model_file": path.name,
                "reason": "공통 검증 구간 다단계 예측 MAE 최소",
            }
    metrics = pd.DataFrame(results)
    backtests = pd.DataFrame(points)
    metrics.to_csv(CACHE / "comparison_metrics.csv", index=False, encoding="utf-8-sig")
    backtests.to_csv(CACHE / "comparison_backtests.csv", index=False,
                     encoding="utf-8-sig")
    manifest = {"trained_at": datetime.now(timezone.utc).isoformat(),
                "baseline_model_version": baseline_metadata["model_version"],
                "training_start_date": start.isoformat(), "training_end_date": end.isoformat(),
                "data_as_of": baseline_metadata["data_as_of"],
                "payments": len(frame), "holiday_days": len(holidays),
                "holiday_count": int(holidays.is_holiday.sum()),
                "substitute_count": int(holidays.is_substitute_holiday.sum()),
                "asos_station_rows": len(station_rows), "asos_days": len(weather),
                "joined_days": len(joined), "feature_rows": len(matrix["A"]),
                "stations": list(station_rows.station_id.unique()),
                "weather_policy": "지역 매핑 없는 7개 관측소 동일 가중 전국 지표; 관측일보다 최소 1일 이전 자료만 입력",
                "experiments": {"A": "내부", "B": "내부+공휴일",
                                "C": "내부+공휴일+과거 ASOS Lag"},
                "selection": selection}
    save_json(CACHE / "selection.json", manifest)
    return manifest, frame, joined, metrics, backtests


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 기존 계약을 유지하면서 저장된 B/C 선정 모델의 일별 예측을 반환한다.
def predict_fusion(metadata, frame, metric, horizon):
    path = CACHE / "selection.json"
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (manifest["baseline_model_version"] != metadata["model_version"] or
            manifest["data_as_of"] != metadata["data_as_of"]):
        return None
    chosen = manifest["selection"].get(f"{metric}:{horizon}")
    if not chosen or chosen["variant"] == "A":
        return None
    holiday_files = sorted(CACHE.glob("holidays_*.csv"))
    holidays = pd.concat([pd.read_csv(file, parse_dates=["date"]) for file in holiday_files],
                         ignore_index=True).set_index("date").sort_index()
    holidays = holidays[~holidays.index.duplicated(keep="first")]
    weather = pd.read_csv(CACHE / "asos_national_daily.csv", parse_dates=["date"]).set_index("date")
    saved = joblib.load(CACHE / chosen["model_file"])
    daily = daily_payments(frame)
    values = recursive_fused(saved["model"], daily, daily.index.max(), horizon,
                             metric, holidays, weather, chosen["variant"])
    if values is None:
        raise ValueError("외부 데이터 기반 예측 입력이 부족합니다")
    if metric == "TRANSACTION_COUNT":
        for item in values:
            item["predicted_value"] = int(round(item["predicted_value"]))
    return {"metric": metric, "model_version": metadata["model_version"] + "+" + chosen["variant"],
            "training_end_date": metadata["training_end_date"],
            "items": [{**item, "lower_bound": None, "upper_bound": None} for item in values],
            "data_as_of": metadata["data_as_of"]}
