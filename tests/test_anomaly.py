# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 이상징후 학습 특성의 미래 누수·평가 복사본·지급기한 규칙을 검증한다.
"""DB를 쓰지 않는 이상징후 핵심 경계 테스트."""

from unittest import TestCase

import pandas as pd

from analytics.anomaly import (injected_rows, settlement_detections,
                               transaction_features, weekly_features)


class AnomalyTests(TestCase):
    # 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 대상 이후 결제 변경이 과거 업종·입점사 기준값에 섞이지 않도록 확인한다.
    def test_transaction_history_is_causal(self):
        dates = pd.date_range("2026-01-01", periods=12)
        raw = pd.DataFrame({"payment_record_id": range(12), "platform_id": ["P"] * 12,
                            "merchant_id": ["M"] * 12, "industry": ["I"] * 12,
                            "payment_amount": [100.0] * 12,
                            "cancel_amount": [0.0] * 12,
                            "payment_method": ["CARD"] * 12,
                            "installment_months": [0] * 12,
                            "payment_at": dates,
                            "payment_date": dates})
        changed = raw.copy()
        changed.loc[11, "payment_amount"] = 999999.0
        first = transaction_features(raw.iloc[[10]], raw)
        second = transaction_features(raw.iloc[[10]], changed)
        self.assertEqual(first.iloc[0].merchant_median, second.iloc[0].merchant_median)
        self.assertEqual(first.iloc[0].industry_amount_ratio,
                         second.iloc[0].industry_amount_ratio)

    # 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 주입 시나리오가 원본 DataFrame을 변경하지 않고 두 강도로 생성되는지 확인한다.
    def test_injection_is_copy_only(self):
        dates = pd.date_range("2026-01-01", periods=30)
        raw = pd.DataFrame({"payment_record_id": range(30),
                            "payment_amount": [100.0] * 30,
                            "payment_at": dates, "payment_date": dates})
        evaluated = injected_rows(raw, "transaction", 42)
        self.assertEqual(raw.payment_amount.sum(), 3000)
        self.assertEqual(set(evaluated.loc[evaluated.injected == 1, "strength"]), {1, 2})
        self.assertEqual(set(evaluated.loc[evaluated.injected == 1, "scenario"]),
                         {"HIGH_AMOUNT", "UNUSUAL_HOUR"})

    # 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 지급 예정 전에는 보류 상태를 기한 초과로 판정하지 않는다.
    def test_settlement_requires_actual_overdue(self):
        rows = pd.DataFrame({"payout_id": ["a"], "platform_id": ["P"],
                             "merchant_id": ["M"], "scheduled_amount": [100.0],
                             "paid_amount": [0.0],
                             "scheduled_at": [pd.Timestamp("2026-12-02")],
                             "completed_at": [pd.NaT]})
        self.assertEqual(settlement_detections(rows, pd.Timestamp("2026-12-01")), [])
        self.assertEqual(len(settlement_detections(rows, pd.Timestamp("2026-12-03"))), 1)
