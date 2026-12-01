# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 이상징후 V2 API의 미학습·목록·상세 실패 응답을 검증한다.
"""저장 탐지 산출물의 HTTP 계층 경계 테스트."""

import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from analytics.api.main import anomalies, anomaly_detail


class AnomalyApiTests(TestCase):
    # 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 모델 미학습 상태가 가짜 결과 대신 422를 반환한다.
    def test_without_model(self):
        with TemporaryDirectory() as directory, patch(
            "analytics.api.main.ANOMALY_OUTPUT", Path(directory)
        ):
            response = anomalies(date(2026, 6, 1), date(2026, 11, 27),
                                 None, None, None, "ALL")
        self.assertEqual(response.status_code, 422)

    # 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: KST 기간 필터와 명세상 상세 404 응답을 확인한다.
    def test_list_and_missing_detail(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "metadata.json").write_text(json.dumps({
                "model_version": "test", "data_as_of": "2026-12-01T00:00:00Z"}),
                encoding="utf-8")
            pd.DataFrame([{"anomaly_id": "a", "detected_at": "2026-11-27T15:30:00Z",
                           "platform_id": "P", "merchant_id": "M", "industry": "I",
                           "metric": "PAYMENT_AMOUNT", "observed_value": 100,
                           "baseline_value": 20, "score": .9, "reason": "검토 대상"}]).to_csv(
                               root / "detections.csv", index=False)
            with patch("analytics.api.main.ANOMALY_OUTPUT", root), patch(
                "analytics.api.main.source_as_of", return_value="2026-12-01T00:00:00Z"
            ):
                listed = anomalies(date(2026, 11, 28), date(2026, 11, 28),
                                   "P", "M", "I", "ALL")
                missing = anomaly_detail("missing")
        self.assertEqual(len(listed["items"]), 1)
        self.assertEqual(missing.status_code, 404)
