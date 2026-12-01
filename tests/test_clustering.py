# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 결제 보존과 전처리, DBSCAN 평가 범위 및 저장 모델 조회 실패를 검증한다.
"""군집 분석 핵심 동작 검증."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd

from analytics.clustering import evaluate_labels
from analytics.clustering_features import (
    MERCHANT_FEATURES, fit_preprocessor, merchant_features, payment_features, prepare_payments,
)
from analytics.clustering_store import ClusteringArtifactError, load_model, read_report


class ClusteringTests(unittest.TestCase):
    def test_feature_contract(self):
        amounts = [2, 3, 40, 50, 80, 9000]
        raw = pd.DataFrame({
            "payment_record_id": range(6), "platform_id": ["P"] * 6,
            "merchant_id": ["M"] * 5 + [None], "industry": ["I"] * 6,
            "payment_amount": amounts, "cancel_amount": [0] * 6,
            "installment_months": [0, 3, 0, 0, 0, None],
            "payment_method": ["CARD"] * 5 + [None],
            "card_issuer": ["WOORI"] * 5 + [None],
            "card_type": ["CREDIT"] * 5 + [None],
            "card_owner_type": ["PERSONAL"] * 5 + [None],
            "easy_pay_provider": [None] * 6, "payment_at": ["2026-06-01 16:00:00"] * 6,
            "payment_date": pd.date_range("2026-06-02", periods=6),
            "loaded_at": ["2026-06-09"] * 6,
        })
        payments = prepare_payments(raw)
        individual = payment_features(payments)
        self.assertEqual(individual.amount.tolist(), amounts)
        self.assertEqual(individual.time_band.tolist(), ["0"] * 6)
        merchants = merchant_features(payments)
        self.assertEqual(merchants.transaction_count.tolist(), [5])
        self.assertAlmostEqual(merchants.active_day_rate.iloc[0], 5 / 6)
        self.assertTrue(pd.isna(merchants.growth_rate.iloc[0]))
        self.assertTrue(pd.notna(merchants.volatility.iloc[0]))
        with self.assertRaisesRegex(ValueError, "중복"):
            prepare_payments(pd.concat([raw, raw.iloc[[0]]]))

    def test_constant_redundant_and_unknown_features(self):
        frame = pd.DataFrame({"total_amount": [10, 20, 30, 40],
                              "transaction_count": [1, 2, 3, 4],
                              "cancel_rate": [0, 0, 0, 0],
                              "card_type": pd.Series(["C", "D", pd.NA, "C"], dtype="string")})
        numeric = [column for column in MERCHANT_FEATURES if column in frame]
        transformer, matrix, report = fit_preprocessor(frame, numeric, ["card_type"])
        self.assertEqual(report["features"], ["total_amount", "card_type"])
        self.assertEqual(set(report["excluded"]), {"transaction_count", "cancel_rate"})
        self.assertAlmostEqual(float(np.square(matrix[0, 1:] - matrix[1, 1:]).sum()), 0.25)
        unknown = frame.iloc[[0]].assign(card_type="NEW")
        self.assertTrue(np.isfinite(transformer.transform(unknown)).all())

    def test_noise_and_undefined_metrics(self):
        matrix = np.array([[0.], [1.], [10.], [11.], [20.]])
        scored = evaluate_labels(matrix, np.array([0, 0, 1, 1, -1]))
        self.assertEqual(scored["evaluation_scope"], "non_noise")
        self.assertEqual(scored["evaluated_rows"], 4)
        self.assertAlmostEqual(scored["noise_ratio"], 0.2)
        self.assertGreater(scored["silhouette"], 0)
        undefined = evaluate_labels(matrix, np.array([0, 0, 0, 0, -1]))
        self.assertIsNone(undefined["silhouette"])
        self.assertIsNone(undefined["davies_bouldin"])
        self.assertIsNone(undefined["calinski_harabasz"])

    def test_read_report_and_model_failures(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.dict("os.environ", {"CLUSTERING_ARTIFACTS_DIR": str(root)}):
                with self.assertRaisesRegex(ClusteringArtifactError, "결과가 없습니다"):
                    read_report("merchant")
                run_id = str(uuid4())
                artifact = root / "runs" / run_id / "merchant"
                artifact.mkdir(parents=True)
                (root / "latest.json").write_text(json.dumps({"run_id": run_id}))
                report = {"schema_version": 1, "run_id": run_id, "family": "merchant",
                          "model_versions": {"scikit-learn": "0"}}
                (artifact / "report.json").write_text(json.dumps(report))
                self.assertEqual(read_report("merchant"), (artifact, report))
                with self.assertRaisesRegex(ClusteringArtifactError, "모델이 없습니다"):
                    load_model("merchant")
                (artifact / "model.joblib").touch()
                with patch("analytics.clustering_store.joblib.load") as deserialize:
                    with self.assertRaisesRegex(ClusteringArtifactError, "버전이 다릅니다"):
                        load_model("merchant")
                    deserialize.assert_not_called()


if __name__ == "__main__":
    unittest.main()
