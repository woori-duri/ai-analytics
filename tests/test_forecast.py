# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 예측 특성의 미래 누수 방지와 미확인 날짜 처리를 검증한다.
"""정보계 예측 핵심 기능의 재현 가능한 입력 테스트."""

from unittest import TestCase

import pandas as pd

from analytics.forecast import daily_payments, feature_row, recursive_forecast, training_rows


class ForecastTests(TestCase):
    # 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 전체 거래가 없는 날짜를 확인된 0건과 구분한다.
    def test_unknown_date_is_not_zero(self):
        rows = pd.DataFrame({
            "payment_record_id": [1, 2],
            "payment_date": pd.to_datetime(["2026-01-01", "2026-01-03"]),
            "payment_amount": [100, 200],
            "industry": ["A", "B"], "platform_id": ["P1", "P2"],
        })
        daily = daily_payments(rows, "INDUSTRY", "A")
        self.assertTrue(pd.isna(daily.at[pd.Timestamp("2026-01-02"), "gross_sales"]))
        self.assertEqual(daily.at[pd.Timestamp("2026-01-03"), "gross_sales"], 0)

    # 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 목표일 이후 실제값 변경이 입력 특성과 다단계 예측에 영향을 주지 않는지 확인한다.
    def test_future_actuals_are_not_features(self):
        dates = pd.date_range("2026-01-01", periods=20)
        original = pd.DataFrame({"gross_sales": list(range(1, 21)),
                                 "transaction_count": [2] * 20}, index=dates)
        changed = original.copy()
        changed.loc["2026-01-11":, "gross_sales"] = 999999
        self.assertEqual(feature_row(pd.Timestamp("2026-01-11"), original),
                         feature_row(pd.Timestamp("2026-01-11"), changed))
        first = recursive_forecast(None, original, pd.Timestamp("2026-01-10"), 7,
                                   "GROSS_SALES")
        second = recursive_forecast(None, changed, pd.Timestamp("2026-01-10"), 7,
                                    "GROSS_SALES")
        self.assertEqual(first, second)

    # 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 누락일과 그 다음 7일을 완전한 학습 표본에서 제외한다.
    def test_lag_window_excludes_unknown_day(self):
        dates = pd.date_range("2026-01-01", periods=20)
        daily = pd.DataFrame({"gross_sales": [100.0] * 20,
                              "transaction_count": [1.0] * 20}, index=dates)
        daily.loc["2026-01-10"] = [float("nan"), float("nan")]
        features, target = training_rows(daily, "GROSS_SALES")
        self.assertNotIn(pd.Timestamp("2026-01-17"), features.index)
        self.assertIn(pd.Timestamp("2026-01-18"), target.index)
