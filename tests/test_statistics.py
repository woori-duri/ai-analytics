# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 통계 기간·차원·비율의 입력 검증과 데이터 부재 처리를 확인한다.
"""DB 없이 실행하는 통계 함수의 경계 입력 테스트."""

from datetime import date
from decimal import Decimal
import unittest

from analytics.statistics import Period, Statistics, fraction


class StatisticsValidationTests(unittest.TestCase):
    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 기간 역전·타입 오류와 분모 부재·실제 0의 비율 처리를 검증한다.
    def test_period_and_fraction(self):
        with self.assertRaises(ValueError):
            Period(date(2026, 11, 2), date(2026, 11, 1))
        with self.assertRaises(ValueError):
            Period("2026-11-01", date(2026, 11, 2))
        self.assertIsNone(fraction(0, 0))
        self.assertIsNone(fraction(None, 2))
        self.assertEqual(fraction(0, 2), Decimal(0))

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 허용되지 않은 집계 단위와 차원·입금 필터를 쿼리 전에 차단하는지 검증한다.
    def test_invalid_grain_and_dimension_rejected_before_query(self):
        stats = Statistics(None)
        period = Period(date(2026, 11, 1), date(2026, 11, 30))
        with self.assertRaises(ValueError):
            stats.payment_series(period, "year")
        for dimensions in ((), ("industry", "industry"), ("payment_amount; DROP TABLE x",)):
            with self.subTest(dimensions=dimensions), self.assertRaises(ValueError):
                stats.cross_analysis(period, dimensions)
        with self.assertRaises(ValueError):
            stats.deposit_summary(Period(period.start, period.end, industry="TRAVEL"))
        with self.assertRaises(ValueError):
            stats.deposit_summary(Period(period.start, period.end, merchant_id="M1"))


if __name__ == "__main__":
    unittest.main()
