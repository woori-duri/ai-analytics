# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: V2 통계 API의 기간 검증, 지표 변환, DB 실패 응답을 확인한다.
"""DB 없이 실행하는 통계 HTTP 계층 단위 테스트."""

from datetime import date
from decimal import Decimal
from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import pymysql
from fastapi import HTTPException

from analytics.api.main import make_period, predictions, read_statistics, sales


class ApiTests(TestCase):
    # 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 역순 기간과 출처 미지원 필터를 400 오류로 거부하는지 확인한다.
    def test_invalid_period_and_scope(self):
        with self.assertRaises(HTTPException) as invalid:
            make_period(date(2026, 12, 2), date(2026, 12, 1))
        self.assertEqual(invalid.exception.status_code, 400)
        with self.assertRaises(HTTPException) as unsupported:
            make_period(date(2026, 12, 1), date(2026, 12, 2), data_scope="REAL")
        self.assertEqual(unsupported.exception.status_code, 400)

    # 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 취소 반영 순매출과 직전 기간 증감률의 응답 값을 확인한다.
    def test_sales_uses_existing_overview(self):
        class StubStatistics:
            def payment_overview(self, period):
                if period.start == date(2026, 10, 1):
                    return {"approved_amount": Decimal(200), "canceled_amount": Decimal(50),
                            "transaction_count": 2, "canceled_count": 1,
                            "average_payment_amount": Decimal(100)}
                return {"approved_amount": Decimal(100), "canceled_amount": Decimal(0),
                        "transaction_count": 1, "canceled_count": 0,
                        "average_payment_amount": Decimal(100)}

        result = sales(StubStatistics(), make_period(date(2026, 10, 1), date(2026, 10, 1)))
        self.assertEqual((result["net_sales"], result["sales_growth_rate"],
                          result["transaction_growth_rate"]), (150, 50.0, 100.0))

    # 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: DB 인증·연결 실패가 비밀값 없이 계약된 500 본문으로 변환되는지 확인한다.
    def test_database_failure(self):
        with patch("analytics.api.main.connect", side_effect=pymysql.OperationalError(2003)):
            response = read_statistics(lambda _stats: None)
        self.assertEqual(response.status_code, 500)
        self.assertIn(b"INTERNAL_ERROR", response.body)

    # 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 학습 전에는 임의 예측값 대신 데이터 부족 본문을 반환하는지 확인한다.
    def test_prediction_without_model(self):
        with TemporaryDirectory() as directory, patch(
            "analytics.api.main.ARTIFACTS", Path(directory)
        ):
            response = predictions(date(2026, 6, 1), date(2026, 11, 27),
                                   "GROSS_SALES", 7)
        self.assertEqual(response.status_code, 422)
        self.assertIn(b"INSUFFICIENT_DATA", response.body)
