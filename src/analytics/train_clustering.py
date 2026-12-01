# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 정보계 결제로 두 군집 모델을 수동 학습하고 분석과 시각화가 완료된 배치를 게시한다.
"""실행 명령은 python -m analytics.train_clustering."""

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd
import pymysql

from analytics.clustering import LIMITATION, select_model, summarize_clusters
from analytics.clustering_features import (
    DEFINITIONS, MERCHANT_FEATURES, PAYMENT_CATEGORICAL, PAYMENT_NUMERIC,
    fit_preprocessor, load_payments, merchant_features, payment_features, prepare_payments,
)
from analytics.clustering_store import SCHEMA_VERSION, model_versions, output_directory
from analytics.clustering_visuals import render_plots
from analytics.forecast import SEED, save_json


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 학습 후보들의 결측률·중복·분포·상관과 범주 빈도를 계산한다.
def describe_data(frame, numeric, categorical):
    variables = frame[[*numeric, *categorical]]
    stats = frame[numeric].astype(float)
    return {
        "missing_counts": variables.isna().sum().to_dict(),
        "repeated_feature_rows": int(variables.duplicated().sum()),
        "numeric_distribution": json.loads(stats.describe().to_json()),
        "spearman": json.loads(stats.corr(method="spearman").to_json()),
        "categorical_counts": {column: variables[column].fillna("UNKNOWN").value_counts().to_dict()
                               for column in categorical},
    }


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 분석별 모델·가공 정보·평가·할당·그림을 저장하고 두 결과가 준비되면 배치 포인터를 교체한다.
def train_clustering(raw, root=None):
    frame = prepare_payments(raw)
    root = output_directory() if root is None else Path(root)
    run_id = str(uuid4())
    base = root / "runs" / run_id
    observed_days = frame.payment_date.nunique()
    metadata = {
        "schema_version": SCHEMA_VERSION, "run_id": run_id,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_as_of": frame.loaded_at.max().isoformat(),
        "start_date": frame.payment_date.min().date().isoformat(),
        "end_date": frame.payment_date.max().date().isoformat(),
        "observed_days": observed_days, "source_payment_rows": len(frame),
        "source_synthetic_rows": int(frame.is_synthetic.eq(1).sum()),
        "source_unknown_origin_rows": int(frame.is_synthetic.isna().sum()),
        "source_cancelled_rows": int(frame.cancelled.sum()),
        "payments_without_merchant_key": int(frame[["platform_id", "merchant_id"]].isna().any(axis=1).sum()),
        "source_missing_counts": frame[raw.columns].isna().sum().to_dict(),
        "seed": SEED, "model_versions": model_versions(), "definitions": DEFINITIONS,
        "limitation": LIMITATION,
    }
    analyses = [
        ("merchant", merchant_features(frame), MERCHANT_FEATURES, []),
        ("payment", payment_features(frame), PAYMENT_NUMERIC, PAYMENT_CATEGORICAL),
    ]
    reports = {}
    for family, features, numeric, categorical in analyses:
        directory = base / family
        directory.mkdir(parents=True)
        eda = describe_data(features, numeric, [*categorical, "industry"])
        preprocessor, matrix, preprocessing = fit_preprocessor(features, numeric, categorical)
        model, labels, evaluation = select_model(matrix)
        clusters, industries = [], []
        if model is not None:
            clusters, industries = summarize_clusters(features, labels, family)
            joblib.dump({"model": model, "preprocessor": preprocessor,
                         "features": preprocessing["features"]}, directory / "model.joblib")
            features.assign(cluster=labels).to_csv(directory / "assignments.csv", index=False)
        save_json(directory / "eda.json", eda)
        save_json(directory / "evaluation.json", evaluation)
        pd.json_normalize(evaluation["candidates"]).to_csv(directory / "evaluation.csv", index=False)
        plots = render_plots(directory, features, preprocessor, matrix, labels, evaluation, numeric)
        report = {
            **metadata, "family": family, "rows": len(features),
            "status": "ready" if model is not None else "insufficient_data",
            "preprocessing": preprocessing, "selection": evaluation["selected"],
            "selection_reason": evaluation["reason"], "clusters": clusters,
            "industry_distribution": industries, "plots": plots,
        }
        save_json(directory / "report.json", report)
        reports[family] = report
    pointer = root / f".latest-{run_id}.tmp"
    save_json(pointer, {"run_id": run_id})
    pointer.replace(root / "latest.json")
    return reports


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 콘솔에 학습 요약이나 접속 정보를 제외한 오류를 출력한다.
def main():
    try:
        reports = train_clustering(load_payments())
    except pymysql.MySQLError:
        raise SystemExit("정보계 DB 조회에 실패했습니다.") from None
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    print(json.dumps({family: {
        "run_id": report["run_id"], "rows": report["rows"],
        "selection": report["selection"], "status": report["status"],
    } for family, report in reports.items()}, ensure_ascii=False))
    return 0 if all(report["status"] == "ready" for report in reports.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
