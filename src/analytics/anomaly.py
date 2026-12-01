# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 정보계 결제·정산을 읽기 전용으로 분석해 규칙과 비지도 모델의 이상징후를 평가·저장한다.
"""B2B 정산 검토용 이상징후 수동 배치 탐지."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import OneClassSVM

from analytics.db import connect
from analytics.forecast import ARTIFACTS, SEED, save_json


OUTPUT = ARTIFACTS / "anomaly"
TRANSACTION_NUMERIC = ["amount_log", "industry_amount_ratio", "merchant_amount_ratio",
                       "hour_sin", "hour_cos", "weekday", "installment_months",
                       "cancel_ratio"]
WEEKLY_NUMERIC = ["gross_log", "transaction_count", "average_log", "cancel_rate",
                  "sales_ratio", "count_ratio", "average_ratio", "prior_volatility",
                  "volatility_ratio"]
CATEGORICAL = ["industry", "payment_method"]


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 필요한 정보계 결제·정산 컬럼만 조회하고 연결·커서를 반환한다.
def load_source():
    with connect() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT payment_record_id, platform_id, merchant_id, industry,
                       payment_amount, cancel_amount, payment_method,
                       installment_months, payment_at, payment_date, loaded_at
                FROM bank_analytics_db.analytics_payment
                ORDER BY payment_at, payment_record_id
            """)
            payments = pd.DataFrame(cursor.fetchall())
            cursor.execute("""
                SELECT payout_id, platform_id, merchant_id, scheduled_amount,
                       paid_amount, scheduled_at, completed_at, payout_status,
                       transfer_status, loaded_at
                FROM bank_analytics_db.analytics_settlement
            """)
            settlements = pd.DataFrame(cursor.fetchall())
    if payments.empty:
        raise ValueError("결제 학습 데이터가 없습니다")
    for name in ("payment_at", "payment_date", "loaded_at"):
        payments[name] = pd.to_datetime(payments[name])
    for name in ("payment_amount", "cancel_amount"):
        payments[name] = pd.to_numeric(payments[name], errors="coerce")
    if payments.payment_record_id.duplicated().any() or payments.payment_amount.isna().any():
        raise ValueError("결제 식별자 중복 또는 금액 결측")
    if not settlements.empty:
        for name in ("scheduled_at", "completed_at", "loaded_at"):
            settlements[name] = pd.to_datetime(settlements[name])
        for name in ("scheduled_amount", "paid_amount"):
            settlements[name] = pd.to_numeric(settlements[name], errors="coerce")
    return payments, settlements


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: API에서 저장 탐지 결과의 DB 기준일이 여전히 최신인지 읽기 전용으로 확인한다.
def source_as_of():
    with connect() as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT MAX(loaded_at) AS stamp FROM bank_analytics_db.analytics_payment")
            payment = cursor.fetchone()["stamp"]
            cursor.execute("SELECT MAX(loaded_at) AS stamp FROM bank_analytics_db.analytics_settlement")
            settlement = cursor.fetchone()["stamp"]
    newest = max(value for value in (payment, settlement) if value is not None)
    return newest.isoformat() + "Z"


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 대상 거래보다 이전 거래만으로 업종·입점사 기준 금액과 시각·수단 특성을 계산한다.
def transaction_features(candidates, reference):
    rows = []
    reference = reference.sort_values("payment_at")
    for item in candidates.itertuples(index=False):
        prior = reference.loc[reference.payment_at < item.payment_at]
        industry = prior.loc[prior.industry == item.industry]
        merchant = prior.loc[(prior.platform_id == item.platform_id) &
                             (prior.merchant_id == item.merchant_id)]
        amount = float(item.payment_amount)
        industry_median = float(industry.payment_amount.median()) if len(industry) >= 10 else None
        merchant_median = float(merchant.payment_amount.median()) if len(merchant) >= 5 else None
        local_hour = (item.payment_at + pd.Timedelta(hours=9)).hour
        rows.append({"source_id": str(item.payment_record_id),
                     "occurred_at": item.payment_at, "payment_date": item.payment_date,
                     "platform_id": item.platform_id, "merchant_id": item.merchant_id,
                     "industry": item.industry or "UNKNOWN",
                     "payment_method": item.payment_method or "UNKNOWN",
                     "payment_amount": amount, "cancel_amount": float(item.cancel_amount or 0),
                     "amount_log": float(np.log1p(amount)),
                     "industry_amount_ratio": amount / industry_median if industry_median else 1.0,
                     "merchant_amount_ratio": amount / merchant_median if merchant_median else 1.0,
                     "industry_median": industry_median, "merchant_median": merchant_median,
                     "industry_history_n": min(len(industry), 30),
                     "merchant_history_n": min(len(merchant), 30),
                     "hour": local_hour,
                     "hour_sin": float(np.sin(2 * np.pi * local_hour / 24)),
                     "hour_cos": float(np.cos(2 * np.pi * local_hour / 24)),
                     "weekday": int(item.payment_date.weekday()),
                     "installment_months": int(item.installment_months or 0),
                     "cancel_ratio": float(item.cancel_amount or 0) / amount if amount else 0.0,
                     "night_history_rate": float(((merchant.payment_at +
                         pd.Timedelta(hours=9)).dt.hour < 6).mean()) if len(merchant) >= 10 else None,
                     "method_history_rate": float((industry.payment_method == item.payment_method).mean())
                     if len(industry) >= 20 else None})
    return pd.DataFrame(rows)


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 관측된 입점사 결제를 주별로 집계하며 미확인 날짜를 0으로 채우지 않는다.
def weekly_aggregate(payments):
    source = payments.dropna(subset=["merchant_id"]).copy()
    source["week_start"] = source.payment_date.dt.to_period("W-SUN").dt.start_time
    grouped = source.groupby(["platform_id", "merchant_id", "industry", "week_start"],
                             dropna=False).agg(
        gross_sales=("payment_amount", "sum"),
        transaction_count=("payment_record_id", "count"),
        cancel_amount=("cancel_amount", "sum"),
        cancel_count=("cancel_amount", lambda values: int((values > 0).sum())),
    ).reset_index()
    grouped["average_amount"] = grouped.gross_sales / grouped.transaction_count
    return grouped.sort_values(["week_start", "platform_id", "merchant_id"]).reset_index(drop=True)


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 같은 입점사의 이전 주만 사용해 매출·건수·취소율·변동성 기준을 계산한다.
def weekly_features(candidates, reference):
    rows = []
    for item in candidates.itertuples(index=False):
        history = reference.loc[(reference.platform_id == item.platform_id) &
                              (reference.merchant_id == item.merchant_id) &
                              (reference.week_start < item.week_start)].sort_values("week_start").tail(6)
        prior, older = history.tail(3), history.head(3) if len(history) == 6 else history.iloc[0:0]
        gross = float(item.gross_sales)
        count = int(item.transaction_count)
        average = gross / count if count else 0.0
        previous_gross = float(prior.gross_sales.median()) if len(prior) == 3 else None
        previous_count = float(prior.transaction_count.median()) if len(prior) == 3 else None
        previous_average = float(prior.average_amount.median()) if len(prior) == 3 else None
        previous_cancel = float((prior.cancel_count / prior.transaction_count).mean()) if len(prior) == 3 else None
        recent_std = float(prior.gross_sales.std(ddof=0)) if len(prior) == 3 else None
        older_std = float(older.gross_sales.std(ddof=0)) if len(older) == 3 else None
        volatility_ratio = recent_std / older_std if recent_std is not None and older_std else None
        rows.append({"source_id": f"{item.platform_id}:{item.merchant_id}:{item.week_start.date()}",
                     "occurred_at": item.week_start + pd.Timedelta(days=6, hours=14, minutes=59),
                     "payment_date": item.week_start + pd.Timedelta(days=6),
                     "platform_id": item.platform_id, "merchant_id": item.merchant_id,
                     "industry": item.industry or "UNKNOWN", "payment_method": "WEEKLY",
                     "gross_sales": gross, "transaction_count": count,
                     "average_amount": average, "cancel_count": int(item.cancel_count),
                     "cancel_rate": int(item.cancel_count) / count if count else 0.0,
                     "gross_log": float(np.log1p(max(gross, 0))),
                     "average_log": float(np.log1p(max(average, 0))),
                     "sales_ratio": gross / previous_gross if previous_gross else 1.0,
                     "count_ratio": count / previous_count if previous_count else 1.0,
                     "average_ratio": average / previous_average if previous_average else 1.0,
                     "prior_volatility": float(prior.gross_sales.std(ddof=0) /
                                               prior.gross_sales.mean()) if len(prior) == 3 and
                                               prior.gross_sales.mean() else 0.0,
                     "volatility_ratio": volatility_ratio if volatility_ratio else 1.0,
                     "prior_gross": previous_gross, "prior_count": previous_count,
                     "prior_average": previous_average, "prior_cancel_rate": previous_cancel,
                     "history_weeks": len(prior), "volatility_comparable": volatility_ratio is not None})
    return pd.DataFrame(rows)


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 시간 분할 후 검증·테스트 복사본에만 두 강도의 통제된 이상징후를 주입한다.
def injected_rows(frame, family, seed):
    rng = np.random.default_rng(seed)
    scenarios = (("HIGH_AMOUNT", "UNUSUAL_HOUR") if family == "transaction" else
                 ("VOLUME_SPIKE", "SALES_DROP", "CANCEL_SPIKE"))
    copies = []
    for scenario in scenarios:
        for strength in (1, 2):
            n = min(8, max(1, len(frame) // (len(scenarios) * 5)))
            selected = frame.iloc[rng.choice(len(frame), size=n, replace=False)].copy()
            selected["injected"] = 1
            selected["scenario"] = scenario
            selected["strength"] = strength
            if family == "transaction":
                selected["payment_record_id"] = (selected.payment_record_id.astype(str) +
                                                  f":{scenario}:{strength}")
            if scenario == "HIGH_AMOUNT":
                selected["payment_amount"] = selected.payment_amount * (6 if strength == 1 else 12)
            elif scenario == "UNUSUAL_HOUR":
                local = selected.payment_date + pd.Timedelta(hours=2 if strength == 1 else 3)
                selected["payment_at"] = local - pd.Timedelta(hours=9)
            elif scenario == "VOLUME_SPIKE":
                factor = 4 if strength == 1 else 8
                selected["transaction_count"] = selected.transaction_count * factor
                selected["gross_sales"] = selected.gross_sales * factor
            elif scenario == "SALES_DROP":
                selected["gross_sales"] = selected.gross_sales * (0.3 if strength == 1 else 0.1)
            elif scenario == "CANCEL_SPIKE":
                selected["cancel_count"] = np.maximum(1, np.ceil(
                    selected.transaction_count * (0.5 if strength == 1 else 0.9))).astype(int)
            if family == "weekly":
                selected["average_amount"] = selected.gross_sales / selected.transaction_count
            copies.append(selected)
    base = frame.copy()
    base["injected"], base["scenario"], base["strength"] = 0, "NONE", 0
    return pd.concat([base, *copies], ignore_index=True)


def input_columns(family):
    return (TRANSACTION_NUMERIC if family == "transaction" else WEEKLY_NUMERIC) + CATEGORICAL


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 학습 구간에만 수치 스케일러와 범주 인코더를 맞추고 5개 후보를 학습한다.
def fit_candidates(train, family):
    numeric = TRANSACTION_NUMERIC if family == "transaction" else WEEKLY_NUMERIC
    transformer = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    values = transformer.fit_transform(train[input_columns(family)])
    scaled_numeric = values[:, :len(numeric)]
    models = {
        "Z_SCORE": {"mean": scaled_numeric.mean(axis=0),
                    "std": scaled_numeric.std(axis=0)},
        "IQR": {"q1": np.quantile(scaled_numeric, .25, axis=0),
                "q3": np.quantile(scaled_numeric, .75, axis=0)},
        "ISOLATION_FOREST": IsolationForest(n_estimators=100, random_state=SEED,
                                              contamination="auto", n_jobs=1).fit(values),
        "LOF_NOVELTY": LocalOutlierFactor(n_neighbors=min(20, len(values)-1),
                                           novelty=True).fit(values),
        "ONE_CLASS_SVM": OneClassSVM(gamma="scale", nu=0.05).fit(values),
    }
    return transformer, models, values


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 모든 모델 점수를 클수록 이상한 방향으로 통일한다.
def anomaly_score(name, model, values):
    if name == "Z_SCORE":
        numeric = values[:, :len(model["mean"])]
        return np.max(np.abs((numeric - model["mean"]) /
                             np.maximum(model["std"], 0.1)), axis=1)
    if name == "IQR":
        numeric = values[:, :len(model["q1"])]
        spread = np.maximum(model["q3"] - model["q1"], 0.1)
        distance = np.maximum(model["q1"] - numeric, numeric - model["q3"])
        return np.max(np.maximum(distance, 0) / spread, axis=1)
    return -model.decision_function(values).ravel()


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 주입 라벨은 임계값·모델 선택과 독립 테스트에만 사용해 평가 지표를 산출한다.
def evaluate_scores(labels, values, threshold):
    predicted = values >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predicted, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1),
            "average_precision": float(average_precision_score(labels, values)),
            "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "review_count": int(predicted.sum())}


def best_threshold(labels, values):
    candidates = np.unique(np.quantile(values, np.linspace(0.5, 0.995, 80)))
    options = [(float(t), evaluate_scores(labels, values, t)) for t in candidates]
    within_budget = [(t, result) for t, result in options
                     if result["false_positive_rate"] <= .10]
    pool = within_budget or options
    return max(pool, key=lambda pair: (pair[1]["f1"],
                                       -pair[1]["false_positive_rate"]))[0]


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 시간순 분할과 동일한 주입 시나리오로 후보 모델을 비교·선정한다.
def evaluate_family(raw, family):
    date_col = "payment_at" if family == "transaction" else "week_start"
    unique_dates = sorted(raw[date_col].dt.normalize().unique())
    if len(unique_dates) < 12:
        return {"status": "INSUFFICIENT_DATA", "reason": "관측 기간 부족"}, None
    train_end = unique_dates[int(len(unique_dates) * .6)]
    validation_end = unique_dates[int(len(unique_dates) * .8)]
    train_raw = raw.loc[raw[date_col] < train_end].copy()
    val_raw = raw.loc[(raw[date_col] >= train_end) & (raw[date_col] < validation_end)].copy()
    test_raw = raw.loc[raw[date_col] >= validation_end].copy()
    if min(len(train_raw), len(val_raw), len(test_raw)) < 20:
        return {"status": "INSUFFICIENT_DATA", "reason": "분할 표본 부족"}, None
    builder = transaction_features if family == "transaction" else weekly_features
    train = builder(train_raw, train_raw)
    validation_source = injected_rows(val_raw, family, SEED)
    test_source = injected_rows(test_raw, family, SEED + 1)
    validation = builder(validation_source, pd.concat([train_raw, val_raw]))
    test = builder(test_source, raw)
    validation["injected"] = validation_source.injected.to_numpy()
    validation["scenario"] = validation_source.scenario.to_numpy()
    test["injected"] = test_source.injected.to_numpy()
    test["scenario"] = test_source.scenario.to_numpy()
    transformer, models, train_values = fit_candidates(train, family)
    validation_values = transformer.transform(validation[input_columns(family)])
    test_values = transformer.transform(test[input_columns(family)])
    reports, test_reports, scored = {}, {}, []
    for name, model in models.items():
        training_scores = anomaly_score(name, model, train_values)
        sorted_training_scores = np.sort(training_scores)
        validation_scores = anomaly_score(name, model, validation_values)
        threshold = float(best_threshold(validation.injected, validation_scores))
        report = evaluate_scores(validation.injected, validation_scores, threshold)
        report["threshold"] = threshold
        reports[name] = report
        testing_scores = anomaly_score(name, model, test_values)
        test_reports[name] = evaluate_scores(test.injected, testing_scores, threshold)
        for split, source, scores in (("validation", validation, validation_scores),
                                      ("test", test, testing_scores)):
            scored.extend({"family": family, "split": split, "model": name,
                           "injected": int(row.injected), "scenario": row.scenario,
                           "score": float(score),
                           "score_percentile": float(np.searchsorted(sorted_training_scores,
                               score, side="right") / len(sorted_training_scores)),
                           "predicted": int(score >= threshold)}
                          for row, score in zip(source.itertuples(), scores))
    winner = max(reports, key=lambda name: (reports[name]["f1"],
                                            -reports[name]["false_positive_rate"],
                                            reports[name]["average_precision"]))
    selected = {"name": winner, "threshold": reports[winner]["threshold"],
                "validation": reports[winner], "test": test_reports[winner],
                "selection_reason": "기존 거래 후보 검토율 10% 이내 임계값 중 주입 검증 F1 최대, 동률이면 검토율 최소",
                "review_budget_met": reports[winner]["false_positive_rate"] <= .10,
                "train_end": pd.Timestamp(train_end).date().isoformat(),
                "validation_end": pd.Timestamp(validation_end).date().isoformat(),
                "train_rows": len(train), "validation_rows": len(validation),
                "test_rows": len(test), "features": input_columns(family)}
    bundle = {"transformer": transformer, "model": models[winner], "name": winner,
              "threshold": selected["threshold"],
              "training_scores": np.sort(anomaly_score(winner, models[winner], train_values)),
              "features": input_columns(family)}
    return {"status": "READY", "selected": selected, "validation": reports,
            "test": test_reports, "scored": scored,
            "injection": {"seed_validation": SEED, "seed_test": SEED + 1,
                          "validation_injected": int(validation.injected.sum()),
                          "test_injected": int(test.injected.sum()),
                          "strengths": [1, 2],
                          "scenarios": sorted(set(validation.scenario) - {"NONE"})}}, bundle


def stable_id(kind, source_id):
    return hashlib.sha256(f"{kind}:{source_id}".encode()).hexdigest()[:20]


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 과거 기준이 충분할 때만 결제·주별 패턴의 명시적인 검토 규칙을 적용한다.
def rule_detections(transactions, weekly):
    found = []

    def add(kind, row, metric, observed, baseline, reason, severity):
        priority = "높음" if severity >= .9 else "보통"
        found.append({"anomaly_id": stable_id(kind, row.source_id),
                      "detected_at": row.occurred_at.isoformat() + "Z",
                      "platform_id": row.platform_id, "merchant_id": row.merchant_id,
                      "industry": row.industry, "metric": metric,
                      "observed_value": float(observed),
                      "baseline_value": float(baseline) if baseline is not None else None,
                      "score": float(min(1, severity)),
                      "reason": reason.split("; 검토 우선순위")[0] + f"; 검토 우선순위 {priority}",
                      "kind": "RULE", "priority": priority,
                      "source_id": row.source_id})

    for row in transactions.itertuples():
        reference = row.merchant_median if row.merchant_median else row.industry_median
        if reference and row.payment_amount >= reference * 4:
            ratio = row.payment_amount / reference
            add("HIGH_AMOUNT", row, "PAYMENT_AMOUNT", row.payment_amount, reference,
                f"규칙 위반·고액 결제: 과거 중위금액의 {ratio:.1f}배; 검토 우선순위 높음",
                min(1, ratio / 8))
        if row.merchant_history_n >= 10 and row.hour < 6 and row.night_history_rate is not None and row.night_history_rate < .05:
            add("UNUSUAL_HOUR", row, "PAYMENT_HOUR", row.hour, None,
                f"규칙 위반·이례적 시간: 현지 {row.hour}시, 과거 야간 비율 {row.night_history_rate:.1%}; 검토 우선순위 보통", .7)
        if row.industry_history_n >= 20 and row.method_history_rate is not None and row.method_history_rate < .02:
            add("RARE_METHOD", row, "PAYMENT_METHOD_FREQUENCY", row.method_history_rate * 100,
                2, "규칙 위반·업종 내 드문 결제 수단; 검토 우선순위 보통", .7)
        if row.installment_months >= 12 and row.industry_history_n >= 20:
            add("LONG_INSTALLMENT", row, "INSTALLMENT_MONTHS", row.installment_months, 12,
                "규칙 기준·12개월 이상 할부 거래; 검토 우선순위 보통", .6)
    for row in weekly.itertuples():
        if row.history_weeks < 3:
            continue
        for kind, metric, value, baseline, ratio, limit, direction in (
            ("SALES_SPIKE", "WEEKLY_GROSS_SALES", row.gross_sales, row.prior_gross, row.sales_ratio, 3, "high"),
            ("SALES_DROP", "WEEKLY_GROSS_SALES", row.gross_sales, row.prior_gross, row.sales_ratio, .3, "low"),
            ("COUNT_SPIKE", "WEEKLY_TRANSACTION_COUNT", row.transaction_count, row.prior_count, row.count_ratio, 3, "high"),
            ("COUNT_DROP", "WEEKLY_TRANSACTION_COUNT", row.transaction_count, row.prior_count, row.count_ratio, .3, "low"),
            ("TICKET_CHANGE", "WEEKLY_AVERAGE_AMOUNT", row.average_amount, row.prior_average, row.average_ratio, 3, "high"),
            ("TICKET_DROP", "WEEKLY_AVERAGE_AMOUNT", row.average_amount, row.prior_average, row.average_ratio, .3, "low"),
        ):
            if baseline and ((ratio >= limit) if direction == "high" else (ratio <= limit)):
                add(kind, row, metric, value, baseline,
                    f"규칙 위반·주간 변화: 과거 3회 관측 주 중위값 대비 {ratio:.2f}배; 검토 우선순위 높음",
                    min(1, ratio / 5) if direction == "high" else 1 - ratio)
        if row.cancel_rate >= .3 and (row.prior_cancel_rate or 0) <= .05:
            add("CANCEL_SPIKE", row, "WEEKLY_CANCEL_RATE", row.cancel_rate * 100,
                (row.prior_cancel_rate or 0) * 100,
                "규칙 위반·취소율 급증: 과거 3회 관측 주 대비 증가; 검토 우선순위 높음", .9)
        if row.volatility_comparable and row.volatility_ratio >= 3:
            add("VOLATILITY_RISE", row, "WEEKLY_VOLATILITY_RATIO", row.volatility_ratio,
                1, f"규칙 위반·이전 3회 관측 주 대비 최근 3회 매출 변동성 {row.volatility_ratio:.1f}배; 검토 우선순위 보통",
                min(1, row.volatility_ratio / 5))
    return found


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 지급기한이 지난 미완료 지급만 정산 운영 규칙으로 판별한다.
def settlement_detections(settlements, now):
    found = []
    for row in settlements.itertuples():
        if (pd.notna(row.scheduled_at) and row.scheduled_at < now and
                (pd.isna(row.completed_at) or float(row.paid_amount or 0) < float(row.scheduled_amount))):
            delay = (now - row.scheduled_at).total_seconds() / 86400
            found.append({"anomaly_id": stable_id("OVERDUE", str(row.payout_id)),
                          "detected_at": row.scheduled_at.isoformat() + "Z",
                          "platform_id": row.platform_id, "merchant_id": row.merchant_id,
                          "industry": None, "metric": "SETTLEMENT_OVERDUE_DAYS",
                          "observed_value": float(delay), "baseline_value": 0.0,
                          "score": float(min(1, delay / 7)),
                          "reason": f"정산 규칙 위반·지급예정 시각 대비 {delay:.1f}일 경과; 검토 우선순위 높음",
                          "kind": "RULE", "priority": "높음",
                          "source_id": str(row.payout_id)})
    return found


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 선정 모델 점수를 학습 분포 백분위로 나타내고 관측 특이사항을 근거로 기록한다.
def model_detections(features, bundle, family):
    values = bundle["transformer"].transform(features[bundle["features"]])
    raw = anomaly_score(bundle["name"], bundle["model"], values)
    result = []
    for row, score in zip(features.itertuples(), raw):
        if score < bundle["threshold"]:
            continue
        percentile = float(np.searchsorted(bundle["training_scores"], score, side="right") /
                           len(bundle["training_scores"]))
        if family == "transaction":
            baseline = row.merchant_median if row.merchant_median else row.industry_median
            observed = row.payment_amount
            metric = "PAYMENT_AMOUNT"
            detail = f"결제금액 {observed:,.0f}원, 과거 기준 {baseline:,.0f}원" if baseline else f"결제금액 {observed:,.0f}원, 과거 비교 표본 부족"
        else:
            baseline = row.prior_gross
            observed = row.gross_sales
            metric = "WEEKLY_GROSS_SALES"
            detail = f"주간 매출 {observed:,.0f}원, 이전 관측 주 기준 {baseline:,.0f}원" if baseline else f"주간 매출 {observed:,.0f}원, 과거 비교 표본 부족"
        priority = "높음" if percentile >= .99 else "보통"
        result.append({"anomaly_id": stable_id("MODEL_" + family, row.source_id),
                       "detected_at": row.occurred_at.isoformat() + "Z",
                       "platform_id": row.platform_id, "merchant_id": row.merchant_id,
                       "industry": row.industry, "metric": metric,
                       "observed_value": float(observed),
                       "baseline_value": float(baseline) if baseline else None,
                       "score": percentile,
                       "reason": f"통계적 이상징후·{bundle['name']} 점수 상위 {100*(1-percentile):.1f}% 구간; 관측 특이사항: {detail}; 검토 우선순위 {priority}",
                       "kind": "MODEL", "priority": priority,
                       "source_id": row.source_id})
    return result


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 실제 DB 기준 EDA·모델·평가·탐지 결과를 기존 산출물과 분리해 저장한다.
def train_all():
    payments, settlements = load_source()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    weekly = weekly_aggregate(payments)
    reports, bundles, score_rows = {}, {}, []
    for family, raw in (("transaction", payments), ("weekly", weekly)):
        report, bundle = evaluate_family(raw, family)
        score_rows.extend(report.pop("scored", []))
        reports[family] = report
        if bundle:
            bundles[family] = bundle
            joblib.dump(bundle, OUTPUT / f"{family}_model.joblib")
    transaction = transaction_features(payments, payments)
    weekly_feature = weekly_features(weekly, weekly)
    detected = rule_detections(transaction, weekly_feature)
    now = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
    detected += settlement_detections(settlements, now)
    for family, features in (("transaction", transaction), ("weekly", weekly_feature)):
        if family in bundles:
            detected += model_detections(features, bundles[family], family)
    loaded = max(payments.loaded_at.max(), settlements.loaded_at.max()
                 if not settlements.empty else payments.loaded_at.max())
    version = "anomaly-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    metadata = {"model_version": version, "trained_at": datetime.now(timezone.utc).isoformat(),
                "data_as_of": loaded.isoformat() + "Z",
                "payment_start": payments.payment_date.min().date().isoformat(),
                "payment_end": payments.payment_date.max().date().isoformat(),
                "payment_rows": len(payments), "settlement_rows": len(settlements),
                "weekly_rows": len(weekly), "merchant_count": int(payments.merchant_id.nunique()),
                "payment_duplicates": int(payments.payment_record_id.duplicated().sum()),
                "payment_missing": {k: int(payments[k].isna().sum()) for k in
                                    ("merchant_id", "payment_amount", "payment_at", "payment_method")},
                "cancel_count": int((payments.cancel_amount > 0).sum()),
                "rules": ["고액·이례적 시간·드문 수단·장기 할부", "주간 매출·건수·평균 금액·취소율 급변",
                          "지급기한 초과"],
                "unavailable_rules": ["계약 수수료 위반: 계약 요율 및 계산액 부재",
                                      "입금 불일치: 결제·지급과 입금의 검증된 연결키 부재",
                                      "정산 보류 증가: 비교 가능한 과거 상태 자료 부재"],
                "training_label_policy": "학습에 정답 라벨 미사용; 검증·테스트 복사본의 통제 주입에만 라벨 사용",
                "evaluation_limit": "Mock 원천 거래를 정상으로 확정하지 않은 주입 시나리오 평가",
                "families": reports,
                "detection_count": len(detected)}
    save_json(OUTPUT / "metadata.json", metadata)
    pd.DataFrame(detected).to_csv(OUTPUT / "detections.csv", index=False,
                                   encoding="utf-8-sig")
    pd.DataFrame(score_rows).to_csv(OUTPUT / "evaluation_scores.csv", index=False,
                                     encoding="utf-8-sig")
    transaction.to_csv(OUTPUT / "transaction_features.csv", index=False,
                       encoding="utf-8-sig")
    weekly_feature.to_csv(OUTPUT / "weekly_features.csv", index=False,
                          encoding="utf-8-sig")
    return metadata, payments, settlements, transaction, weekly_feature, detected
