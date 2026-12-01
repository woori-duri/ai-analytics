# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 정보계 및 공식 공공데이터의 EDA·모델 평가·예측을 발표용 PNG와 원본 CSV로 저장한다.
"""예측 실험의 재실행 가능한 시각화."""

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from analytics.forecast import ARTIFACTS, daily_payments, training_rows


def setup_style():
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    sns.set_theme(style="whitegrid", font="Malgun Gothic", palette="Blues")


def save_plot(fig, name):
    target = ARTIFACTS / "plots" / f"{name}.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(target, dpi=320, bbox_inches="tight")
    plt.close(fig)
    return str(target)


def label(ax):
    ax.text(0.99, 0.01, "테스트용 가상 거래 데이터", ha="right", va="bottom",
            transform=ax.transAxes, fontsize=8, color="#666666")


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 결제 분포·누락·기간·단위·시간 패턴과 입력 변수 상관관계를 그린다.
def draw_eda(frame, eda):
    daily = daily_payments(frame)
    daily.to_csv(ARTIFACTS / "eda" / "daily.csv", encoding="utf-8-sig")
    created = []
    fig, ax = plt.subplots(figsize=(8, 4))
    missing = {**eda["missing"], "미분류 날짜": len(eda["unclassified_days"])}
    ax.bar(list(missing), list(missing.values()))
    ax.set_title("결측치 및 수집 상태")
    ax.set_ylabel("건 또는 일")
    ax.tick_params(axis="x", rotation=45)
    label(ax)
    created.append(save_plot(fig, "eda_missing"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(frame.payment_amount.astype(float), bins=30, ax=axes[0])
    axes[0].set_title("결제 금액 분포")
    axes[0].set_xlabel("원")
    sns.boxplot(x=frame.payment_amount.astype(float), ax=axes[1])
    axes[1].set_title("결제 금액 Box Plot")
    axes[1].set_xlabel("원")
    label(axes[1])
    created.append(save_plot(fig, "eda_amount_distribution"))

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axes[0].plot(daily.index, daily.gross_sales, color="#1b4f91")
    axes[0].set_title("일별 결제 금액")
    axes[0].set_ylabel("원")
    axes[1].plot(daily.index, daily.transaction_count, color="#318a72")
    axes[1].set_title("일별 결제 건수")
    axes[1].set_ylabel("건")
    label(axes[1])
    created.append(save_plot(fig, "eda_daily"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, column, title in ((axes[0], "industry", "업종별 결제 규모"),
                              (axes[1], "platform_id", "플랫폼별 결제 규모")):
        values = frame.groupby(column).payment_amount.sum().sort_values(ascending=False)
        values.plot.bar(ax=ax, color="#3672ad")
        ax.set_title(title)
        ax.set_ylabel("원")
        ax.tick_params(axis="x", rotation=55)
    label(axes[1])
    created.append(save_plot(fig, "eda_groups"))

    grouped = frame.assign(weekday=frame.payment_date.dt.weekday,
                           month=frame.payment_date.dt.month)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    grouped.groupby("weekday").payment_amount.sum().plot.bar(ax=axes[0])
    grouped.groupby("month").payment_amount.sum().plot.bar(ax=axes[1])
    axes[0].set_title("요일별 결제 금액")
    axes[1].set_title("월별 결제 금액")
    for ax in axes:
        ax.set_ylabel("원")
    label(axes[1])
    created.append(save_plot(fig, "eda_calendar"))

    features, _ = training_rows(daily, "GROSS_SALES")
    features.to_csv(ARTIFACTS / "eda" / "features.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(features.corr(), cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("입력 변수 상관관계")
    label(ax)
    created.append(save_plot(fig, "eda_correlation"))
    return created


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 실제 검증 지표와 테스트 잔차 및 지원 모델 중요도를 시각화한다.
def draw_evaluation(metadata):
    created = []
    rows = []
    for key, unit in metadata["units"].items():
        for metric, report in unit["metrics"].items():
            for model, horizons in report.get("models", {}).items():
                for horizon, values in horizons.items():
                    if values:
                        rows.append({"unit": key, "metric": metric, "model": model,
                                     "horizon_days": int(horizon), **values})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(ARTIFACTS / "evaluation" / "metrics.csv", index=False,
                   encoding="utf-8-sig")
    overall = metrics.loc[(metrics.unit == "ALL:ALL") &
                          (metrics.metric == "GROSS_SALES") &
                          (metrics.horizon_days == 7)]
    for column, title in (("mae", "모델별 MAE"), ("rmse", "모델별 RMSE"),
                          ("wape", "모델별 WAPE")):
        fig, ax = plt.subplots(figsize=(9, 4))
        sns.barplot(data=overall, x="model", y=column, ax=ax)
        ax.set_title(f"{title} · 전체 매출 · 7일")
        ax.tick_params(axis="x", rotation=25)
        ax.set_ylabel("원" if column != "wape" else "%")
        label(ax)
        created.append(save_plot(fig, f"evaluation_{column}"))

    backtests = pd.read_csv(ARTIFACTS / "evaluation" / "backtests.csv")
    selected = metadata["units"]["ALL:ALL"]["metrics"]["GROSS_SALES"]["selected"]["7"]
    actual = backtests.loc[(backtests.unit_type == "ALL") &
                           (backtests.metric == "GROSS_SALES") &
                           (backtests.horizon_days == 7) &
                           (backtests.split == "test") &
                           (backtests.model == selected["model"])].copy()
    if not actual.empty:
        actual["date"] = pd.to_datetime(actual["date"])
        actual = actual.sort_values("date")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(actual.date, actual.actual, label="실제")
        ax.plot(actual.date, actual.predicted, label="예측")
        ax.set_title("독립 테스트 · 실제값과 예측값")
        ax.set_ylabel("원")
        ax.legend()
        label(ax)
        created.append(save_plot(fig, "evaluation_actual_predicted"))

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].scatter(actual.actual, actual.predicted, alpha=0.6)
        axes[0].set_title("실제값과 예측값 산점도")
        axes[0].set_xlabel("실제 원")
        axes[0].set_ylabel("예측 원")
        sns.histplot(actual.actual - actual.predicted, bins=15, ax=axes[1])
        axes[1].set_title("예측 잔차 분포")
        axes[1].set_xlabel("원")
        label(axes[1])
        created.append(save_plot(fig, "evaluation_scatter_residual"))

    for metric in ("GROSS_SALES", "TRANSACTION_COUNT"):
        options = metadata["units"]["ALL:ALL"]["metrics"][metric]["selected"]
        chosen = next((value for value in options.values()
                       if value["status"] == "READY" and value["model"] != "BASELINE_7D"), None)
        if chosen is None:
            continue
        estimator = joblib.load(ARTIFACTS / chosen["model_file"])["model"]
        importance = getattr(estimator, "feature_importances_",
                             getattr(estimator, "coef_", None))
        if importance is None:
            continue
        values = pd.Series(importance, index=metadata["units"]["ALL:ALL"]["metrics"]
                           [metric]["feature_names"]).sort_values()
        fig, ax = plt.subplots(figsize=(9, 5))
        values.plot.barh(ax=ax)
        metric_name = "결제 금액" if metric == "GROSS_SALES" else "결제 건수"
        ax.set_title(f"입력 변수 중요도 · {metric_name}")
        label(ax)
        created.append(save_plot(fig, f"evaluation_importance_{metric.lower()}"))
    return created


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 저장된 실제 예측과 최근 실적 및 업종별 7일 변화를 그린다.
def draw_future(frame):
    created = []
    future = pd.read_json(ARTIFACTS / "predictions" / "future.json")
    if future.empty:
        return created
    daily = daily_payments(frame)
    for metric, column, unit in (("GROSS_SALES", "gross_sales", "원"),
                                 ("TRANSACTION_COUNT", "transaction_count", "건")):
        predicted = future.loc[(future.unit_type == "ALL") &
                               (future.metric == metric) &
                               (future.horizon_days == 30)].copy()
        if predicted.empty:
            continue
        predicted["date"] = pd.to_datetime(predicted["date"])
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(daily.tail(30).index, daily.tail(30)[column], label="과거 실제")
        ax.plot(predicted.date, predicted.predicted_value, label="미래 예측")
        metric_name = "결제 금액" if metric == "GROSS_SALES" else "결제 건수"
        ax.set_title(f"과거 실적과 미래 {metric_name} 예측")
        ax.set_ylabel(unit)
        ax.legend()
        label(ax)
        created.append(save_plot(fig, f"future_{column}"))
    changes = []
    for industry in sorted(frame.industry.dropna().unique()):
        prior = daily_payments(frame, "INDUSTRY", industry).gross_sales.tail(7).sum()
        predicted = future.loc[(future.unit_type == "INDUSTRY") &
                               (future.unit_id == industry) &
                               (future.metric == "GROSS_SALES") &
                               (future.horizon_days == 7)].predicted_value.sum()
        changes.append({"industry": industry, "previous_7d": float(prior),
                        "predicted_7d": float(predicted)})
    change_frame = pd.DataFrame(changes)
    change_frame.to_csv(ARTIFACTS / "predictions" / "industry_change.csv",
                        index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(9, 4))
    change_frame.set_index("industry")[["previous_7d", "predicted_7d"]].plot.bar(ax=ax)
    ax.set_title("업종별 최근 7일 실적과 향후 7일 예측")
    ax.set_ylabel("원")
    ax.tick_params(axis="x", rotation=0)
    label(ax)
    created.append(save_plot(fig, "future_industry_change"))
    return created


def render_all(frame, metadata, eda):
    setup_style()
    return draw_eda(frame, eda) + draw_evaluation(metadata) + draw_future(frame)


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 실제 공공데이터 결합·A/B/C 평가·독립 테스트 결과를 320 DPI로 시각화한다.
def draw_public_fusion(frame, joined, metrics, backtests, selection):
    from analytics.public_fusion import aligned_training

    setup_style()
    created = []
    data = joined.copy()
    data["weekday"] = data.index.weekday
    data["day_type"] = "기타"
    data.loc[(data.weekday < 5) & (data.is_holiday == 0), "day_type"] = "평일"
    data.loc[data.is_holiday == 1, "day_type"] = "공휴일"
    compare = data.loc[data.day_type.isin(["평일", "공휴일"])]
    summary = compare.groupby("day_type")[["gross_sales", "transaction_count"]].mean()
    summary.to_csv(ARTIFACTS / "public_data" / "holiday_pattern.csv", encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, unit in ((axes[0], "gross_sales", "원"),
                          (axes[1], "transaction_count", "건")):
        summary[col].plot.bar(ax=ax, color="#3672ad")
        ax.set_title(f"공휴일과 평일의 평균 결제 {unit}")
        ax.set_ylabel(unit)
        ax.tick_params(axis="x", rotation=0)
    label(axes[1])
    created.append(save_plot(fig, "public_holiday_pattern"))

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, x, y, unit in ((axes[0, 0], "mean_temperature", "gross_sales", "원"),
                           (axes[0, 1], "mean_temperature", "transaction_count", "건"),
                           (axes[1, 0], "mean_precipitation", "gross_sales", "원"),
                           (axes[1, 1], "mean_precipitation", "transaction_count", "건")):
        ax.scatter(data[x], data[y], alpha=0.55)
        ax.set_xlabel("전국 대표 평균 기온 °C" if x == "mean_temperature"
                      else "전국 대표 평균 강수량 mm")
        ax.set_ylabel(unit)
        ax.set_title(f"기상 지표와 결제 {unit}의 관찰 관계")
    label(axes[1, 1])
    created.append(save_plot(fig, "public_weather_relation"))

    holiday = data[["is_holiday", "is_substitute_holiday"]]
    weather = data[["mean_temperature", "mean_precipitation", "rain_station_ratio"]]
    matrix, _ = aligned_training(daily_payments(frame), holiday, weather, "GROSS_SALES")
    matrix["C"].to_csv(ARTIFACTS / "public_data" / "fused_features.csv",
                       encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(11, 8))
    sns.heatmap(matrix["C"].corr(), cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("공휴일·전국 대표 기상 Lag 특성 상관관계")
    label(ax)
    created.append(save_plot(fig, "public_feature_correlation"))

    valid = metrics.loc[metrics.split == "validation"].copy()
    best = valid.sort_values("mae").groupby(["variant", "metric", "horizon_days"]).first().reset_index()
    best.to_csv(ARTIFACTS / "public_data" / "best_by_experiment.csv", index=False,
                encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric, unit in ((axes[0], "GROSS_SALES", "원"),
                             (axes[1], "TRANSACTION_COUNT", "건")):
        subset = best.loc[best.metric == metric]
        sns.barplot(data=subset, x="horizon_days", y="mae", hue="variant", ax=ax)
        ax.set_title(f"A/B/C 검증 MAE · 결제 {'금액' if unit == '원' else '건수'}")
        ax.set_xlabel("예측 기간 일")
        ax.set_ylabel(unit)
    label(axes[1])
    created.append(save_plot(fig, "public_experiment_mae"))

    best["case"] = best.metric + " / " + best.horizon_days.astype(str) + "일"
    pivot = best.pivot(index="case", columns="variant", values="mae")
    changes = pivot.div(pivot["A"], axis=0).sub(1).mul(100)
    changes.to_csv(ARTIFACTS / "public_data" / "mae_change_pct.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(9, 4))
    changes[["B", "C"]].plot.bar(ax=ax)
    ax.axhline(0, color="#333333", linewidth=1)
    ax.set_title("공공데이터 추가 전후 검증 MAE 변화")
    ax.set_ylabel("A 대비 변화 % · 음수는 개선")
    ax.tick_params(axis="x", rotation=20)
    label(ax)
    created.append(save_plot(fig, "public_error_change"))

    fig, axes = plt.subplots(2, 1, figsize=(11, 7))
    for ax, metric, unit in ((axes[0], "GROSS_SALES", "원"),
                             (axes[1], "TRANSACTION_COUNT", "건")):
        chosen = selection[f"{metric}:7"]
        subset = backtests.loc[(backtests.metric == metric) &
                               (backtests.horizon_days == 7) &
                               (backtests.split == "test") &
                               (backtests.variant == chosen["variant"]) &
                               (backtests.model == chosen["model"])].copy()
        subset["date"] = pd.to_datetime(subset.date)
        subset = subset.sort_values("date")
        ax.plot(subset.date, subset.actual, label="실제")
        ax.plot(subset.date, subset.predicted, label="예측")
        ax.set_title(f"최종 선정 {chosen['variant']} / {chosen['model']} · 독립 테스트")
        ax.set_ylabel(unit)
        ax.legend()
    label(axes[1])
    created.append(save_plot(fig, "public_selected_actual_predicted"))
    return created
