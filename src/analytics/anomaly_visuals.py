# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 실제 정보계 EDA·주입 평가·탐지 결과를 발표용 320 DPI PNG로 그린다.
"""이상징후 탐지 결과의 재실행 가능한 시각화."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_recall_curve

from analytics.forecast_visuals import label, save_plot, setup_style
from analytics.anomaly import OUTPUT, TRANSACTION_NUMERIC, WEEKLY_NUMERIC


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 결제 분포·업종·시각·주간 변동성과 입력 상관관계를 실제 DB에서 그린다.
def draw_eda(payments, transaction, weekly):
    created = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(payments.payment_amount.astype(float), bins=30, ax=axes[0])
    axes[0].set_title("결제 금액 분포")
    axes[0].set_xlabel("원")
    sns.boxplot(x=payments.payment_amount.astype(float), ax=axes[1])
    axes[1].set_title("결제 금액 Box Plot")
    axes[1].set_xlabel("원")
    label(axes[1])
    created.append(save_plot(fig, "anomaly_eda_amount"))

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.boxplot(data=payments, x="industry", y="payment_amount", ax=ax)
    ax.set_title("업종별 결제 금액 범위")
    ax.set_ylabel("원")
    ax.tick_params(axis="x", rotation=30)
    label(ax)
    created.append(save_plot(fig, "anomaly_eda_industry"))

    hourly = transaction.groupby("hour").agg(
        count=("source_id", "count"), amount=("payment_amount", "sum"))
    hourly.to_csv(OUTPUT / "hourly_pattern.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(10, 4))
    hourly["count"].plot.bar(ax=ax)
    ax.set_title("서울 시각별 결제 건수")
    ax.set_xlabel("시")
    ax.set_ylabel("건")
    label(ax)
    created.append(save_plot(fig, "anomaly_eda_hour"))

    weekly_time = weekly.groupby(weekly.payment_date).gross_sales.sum().sort_index()
    fig, ax = plt.subplots(figsize=(10, 4))
    weekly_time.plot(ax=ax, label="주간 매출")
    weekly_time.rolling(4, min_periods=2).std().plot(ax=ax, label="직전 4주 변동성")
    ax.set_title("입점사 합산 주별 매출과 변동성")
    ax.set_ylabel("원")
    ax.legend()
    label(ax)
    created.append(save_plot(fig, "anomaly_eda_weekly"))

    for name, data, columns in (("transaction", transaction, TRANSACTION_NUMERIC),
                                ("weekly", weekly, WEEKLY_NUMERIC)):
        fig, ax = plt.subplots(figsize=(10, 7))
        sns.heatmap(data[columns].corr(), cmap="RdBu_r", center=0, ax=ax)
        ax.set_title(f"{name} 입력 특성 상관관계")
        label(ax)
        created.append(save_plot(fig, f"anomaly_eda_correlation_{name}"))
    return created


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 5개 탐지법의 주입 검증 지표·점수·독립 테스트 결과를 원본 CSV에서 그린다.
def draw_evaluation(metadata):
    scored = pd.read_csv(OUTPUT / "evaluation_scores.csv")
    rows = []
    for family, report in metadata["families"].items():
        if report["status"] != "READY":
            continue
        for split in ("validation", "test"):
            for name, values in report[split].items():
                rows.append({"family": family, "split": split, "model": name, **values})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUTPUT / "evaluation_metrics.csv", index=False, encoding="utf-8-sig")
    created = []
    for family in ("transaction", "weekly"):
        family_name = "개별 결제" if family == "transaction" else "입점사 주별"
        subset = metrics.loc[(metrics.family == family) & (metrics.split == "validation")]
        if subset.empty:
            continue
        fig, ax = plt.subplots(figsize=(11, 4))
        tidy = subset.melt(id_vars="model", value_vars=["precision", "recall", "f1"],
                           var_name="metric", value_name="value")
        sns.barplot(data=tidy, x="model", y="value", hue="metric", ax=ax)
        ax.set_title(f"{family_name} · 주입 검증 Precision / Recall / F1")
        ax.set_xlabel("탐지 모델")
        ax.set_ylabel("평가 지표")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=25)
        label(ax)
        created.append(save_plot(fig, f"anomaly_evaluation_{family}"))

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        val = scored.loc[(scored.family == family) & (scored.split == "validation")]
        selected = metadata["families"][family]["selected"]["name"]
        sns.histplot(data=val.loc[val.model == selected], x="score_percentile", hue="injected",
                     bins=25, element="step", ax=axes[0])
        axes[0].set_title("기존 거래 후보와 주입 이상징후 점수 백분위")
        axes[0].set_xlabel("학습 분포 대비 이상 점수 백분위")
        sns.boxplot(data=val, x="model", y="score_percentile", ax=axes[1])
        axes[1].set_title("모델별 이상 점수 백분위 · 클수록 이상")
        axes[1].set_ylabel("백분위 · 0~1")
        axes[1].set_xlabel("탐지 모델")
        axes[1].tick_params(axis="x", rotation=30)
        label(axes[1])
        created.append(save_plot(fig, f"anomaly_scores_{family}"))

        chosen = subset.loc[subset.model == selected].iloc[0]
        matrix = np.array([[chosen.tn, chosen.fp], [chosen.fn, chosen.tp]])
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(matrix, annot=True, fmt=".0f", cmap="Blues", ax=ax,
                    xticklabels=["검토 제외", "검토 대상"],
                    yticklabels=["기존 후보", "주입 이상"])
        ax.set_title(f"{family_name} · 검증 혼동행렬 · {selected}")
        label(ax)
        created.append(save_plot(fig, f"anomaly_confusion_{family}"))

        fig, ax = plt.subplots(figsize=(7, 5))
        for name in subset.model:
            candidate = val.loc[val.model == name]
            precision, recall, _ = precision_recall_curve(candidate.injected,
                                                            candidate.score)
            ax.plot(recall, precision, label=name)
        ax.set_title(f"{family_name} · Precision-Recall 곡선")
        ax.set_xlabel("재현율")
        ax.set_ylabel("정밀도")
        ax.legend(fontsize=8)
        label(ax)
        created.append(save_plot(fig, f"anomaly_pr_curve_{family}"))

        fig, ax = plt.subplots(figsize=(9, 4))
        sns.barplot(data=subset, x="model", y="false_positive_rate", ax=ax)
        ax.set_title(f"{family_name} · 기존 거래 후보 검토 비율")
        ax.set_ylabel("비율")
        ax.tick_params(axis="x", rotation=25)
        label(ax)
        created.append(save_plot(fig, f"anomaly_fpr_{family}"))

        scenario = val.loc[(val.model == selected) & (val.injected == 1)].groupby(
            "scenario").predicted.agg(["count", "mean"])
        scenario.to_csv(OUTPUT / f"scenario_{family}.csv", encoding="utf-8-sig")
        fig, ax = plt.subplots(figsize=(8, 4))
        scenario["mean"].plot.bar(ax=ax)
        ax.set_title(f"{family_name} · 주입 시나리오별 탐지율")
        ax.set_ylabel("탐지율")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=25)
        label(ax)
        created.append(save_plot(fig, f"anomaly_scenarios_{family}"))
    return created


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 실제 DB 탐지의 유형·시점·업종·플랫폼 분포를 주입 데이터와 분리해 그린다.
def draw_detections(payments, detections):
    created = []
    found = pd.DataFrame(detections)
    if found.empty:
        return created
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    found.groupby("kind").size().plot.bar(ax=axes[0])
    found.groupby("metric").size().sort_values(ascending=False).head(10).plot.bar(ax=axes[1])
    axes[0].set_title("실제 정보계 탐지 방식")
    axes[1].set_title("실제 정보계 탐지 유형")
    for ax in axes:
        ax.set_ylabel("건")
        ax.tick_params(axis="x", rotation=35)
    label(axes[1])
    created.append(save_plot(fig, "anomaly_detected_distribution"))

    daily = payments.groupby("payment_date").payment_amount.sum().sort_index()
    flagged = found.loc[found.metric.isin(["PAYMENT_AMOUNT", "WEEKLY_GROSS_SALES"])].copy()
    flagged["day"] = pd.to_datetime(flagged.detected_at).dt.tz_localize(None).dt.normalize()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(daily.index, daily.values, label="일별 실제 결제")
    for day in flagged.day.drop_duplicates():
        ax.axvline(day, color="#bf5b46", alpha=.1)
    ax.set_title("일별 결제와 탐지 시점")
    ax.set_ylabel("원")
    label(ax)
    created.append(save_plot(fig, "anomaly_detected_timeline"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    found.groupby("industry").size().plot.bar(ax=axes[0])
    found.groupby("platform_id").size().plot.bar(ax=axes[1])
    axes[0].set_title("업종별 탐지 건수")
    axes[1].set_title("플랫폼별 탐지 건수")
    for ax in axes:
        ax.set_ylabel("건")
        ax.tick_params(axis="x", rotation=45)
    label(axes[1])
    created.append(save_plot(fig, "anomaly_detected_groups"))
    return created


def render_all(metadata, payments, transaction, weekly, detections):
    setup_style()
    return (draw_eda(payments, transaction, weekly) + draw_evaluation(metadata) +
            draw_detections(payments, detections))
