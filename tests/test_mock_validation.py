# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: Mock 원천의 독립 SQL 집계와 격리 ETL·통계 결과를 비교한다.
"""실제 MySQL Mock 원천을 사용하는 선택 실행 통합 검증."""

from datetime import date, timedelta
import json
import os
import unittest

from analytics.db import connect
from analytics.mock_validation import SCHEMA, ValidationConnection, run
from analytics.statistics import Period, Statistics


@unittest.skipUnless(os.getenv("MOCK_VALIDATION") == "1", "Mock 통합 검증 비활성")
class MockValidationTests(unittest.TestCase):
    # 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 재실행 전후 원천·대외계·정보계 건수와 금액 및 불일치 귀속을 검증한다.
    def test_etl_counts_amounts_and_idempotency(self):
        first = run()
        second = run()
        self.assertEqual(first["source"], {"pg": 1000, "platform": 1000})
        self.assertEqual(first, second)
        with connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT COUNT(*) n,SUM(amount_krw) total FROM pg_db.pg_transaction")
                source = cursor.fetchone()
                cursor.execute(f"SELECT COUNT(*) n,SUM(payment_amount) total,COUNT(DISTINCT payment_record_id) unique_n FROM {SCHEMA}.analytics_payment")
                target = cursor.fetchone()
                self.assertEqual((source["n"], source["total"]), (target["n"], target["total"]))
                self.assertEqual(target["n"], target["unique_n"])
                cursor.execute(f"SELECT SUM(card_amount_krw) card_total,SUM(payment_amount) payment_total FROM {SCHEMA}.analytics_payment")
                amounts = cursor.fetchone()
                self.assertEqual(amounts["card_total"], amounts["payment_total"])
                cursor.execute(f"SELECT COUNT(*) n FROM {SCHEMA}.interface_pg_payment")
                self.assertEqual(cursor.fetchone()["n"], source["n"])
                cursor.execute(f"SELECT COUNT(*) n FROM {SCHEMA}.analytics_payment WHERE merchant_id IS NULL")
                self.assertEqual(cursor.fetchone()["n"], 2)

    # 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: PG JSON 카드·간편결제 속성의 NULL·0·false가 정보계에 그대로 남는지 확인한다.
    def test_json_attributes_preserved(self):
        fields = ("payment_method", "card_issuer", "card_acquirer", "card_type",
                  "card_owner_type", "installment_months", "is_interest_free",
                  "interest_payer", "card_amount_krw", "use_card_point",
                  "easy_pay_provider", "easy_pay_funding_type", "easy_pay_amount_krw",
                  "easy_pay_discount_amount_krw")
        with connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(f"""SELECT t.source_attributes,p.* FROM pg_db.pg_transaction t
                    JOIN {SCHEMA}.analytics_payment p ON p.pg_id=t.pg_id AND p.payment_id=t.payment_id""")
                rows = cursor.fetchall()
        self.assertEqual(len(rows), 1000)
        for row in rows:
            attributes = json.loads(row["source_attributes"])
            for field in fields:
                self.assertEqual(row[field], attributes.get(field), (row["payment_id"],field))

    # 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: PG 원천의 서울 승인일·카드 속성을 독립 집계해 통계 함수와 대조한다.
    def test_statistics_against_source_sql(self):
        with connect() as connection:
            stats = Statistics(ValidationConnection(connection))
            with connection.cursor() as cursor:
                cursor.execute("SELECT MIN(DATE(DATE_ADD(approved_at,INTERVAL 9 HOUR))) first_day,MAX(DATE(DATE_ADD(approved_at,INTERVAL 9 HOUR))) last_day FROM pg_db.pg_transaction")
                bounds = cursor.fetchone()
                period = Period(bounds["first_day"], bounds["last_day"])
                cursor.execute("SELECT COUNT(*) n,SUM(amount_krw) total FROM pg_db.pg_transaction")
                expected = cursor.fetchone()
                actual = stats.payment_overview(period)
                self.assertEqual((actual["transaction_count"],actual["approved_amount"]),
                                 (expected["n"],expected["total"]))
                self.assertEqual(actual["average_payment_amount"], expected["total"] / expected["n"])
                cursor.execute("""SELECT JSON_UNQUOTE(JSON_EXTRACT(source_attributes,'$.card_issuer')) issuer,
                    COUNT(*) n FROM pg_db.pg_transaction GROUP BY issuer""")
                issuer_counts = {r["issuer"]:r["n"] for r in cursor.fetchall()}
                actual_issuers = stats.issuer_share(period)
                self.assertEqual({r["issuer"]:r["transaction_count"] for r in actual_issuers["issuers"]}, issuer_counts)
                self.assertEqual(actual_issuers["known_issuer_count"], sum(issuer_counts.values()))
                cursor.execute("""SELECT DATE(DATE_ADD(approved_at,INTERVAL 9 HOUR)) day,
                    COUNT(*) n,SUM(amount_krw) total FROM pg_db.pg_transaction GROUP BY day""")
                daily = {r["day"]:(r["n"],r["total"]) for r in cursor.fetchall()}
                self.assertEqual({r["period_start"]:(r["transaction_count"],r["approved_amount"])
                                  for r in stats.payment_series(period)}, daily)
                month = Period(date(2026, 7, 1), date(2026, 7, 31))
                prior_start = month.start - timedelta(days=31)
                cursor.execute("""SELECT SUM(CASE WHEN DATE(DATE_ADD(approved_at,INTERVAL 9 HOUR)) BETWEEN %s AND %s THEN amount_krw END) current_total,
                    SUM(CASE WHEN DATE(DATE_ADD(approved_at,INTERVAL 9 HOUR)) BETWEEN %s AND %s THEN amount_krw END) prior_total FROM pg_db.pg_transaction""",
                    (month.start,month.end,prior_start,month.start-timedelta(days=1)))
                amounts = cursor.fetchone()
                expected_growth = ((amounts["current_total"]-amounts["prior_total"])/amounts["prior_total"]
                                   if amounts["prior_total"] else None)
                self.assertEqual(stats.payment_growth(month)["approved_amount_growth"],expected_growth)


if __name__ == "__main__":
    unittest.main()
