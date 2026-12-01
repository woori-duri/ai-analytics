# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: MySQL 세션 임시 정보계 데이터로 통계·시계열·교차 분석의 실제 SQL 결과를 검증한다.
"""STATISTICS_MYSQL_INTEGRATION=1에서만 실행하는 읽기 전용 통계 연동 테스트."""

import os
from datetime import date, datetime
from decimal import Decimal
import unittest

from analytics.db import connect
from analytics.statistics import Period, Statistics


TABLES = ("analytics_payment", "analytics_settlement", "analytics_deposit")
NOW = datetime(2026, 11, 30, 0, 0)


class TemporaryCursor:
    def __init__(self, cursor):
        self.cursor = cursor

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.cursor.close()

    def execute(self, sql, params):
        for table in TABLES:
            sql = sql.replace(f"bank_analytics_db.{table}",
                              f"bank_analytics_db.tmp_stats_{table}")
        return self.cursor.execute(sql, params)

    def fetchall(self):
        return self.cursor.fetchall()


class TemporaryConnection:
    def __init__(self, connection):
        self.connection = connection

    def cursor(self):
        return TemporaryCursor(self.connection.cursor())


# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 세션에서만 존재하는 정보계 테이블에 가짜 결제·정산·입금을 입력한다.
def seed(cursor):
    for table in TABLES:
        cursor.execute(f"CREATE TEMPORARY TABLE bank_analytics_db.tmp_stats_{table} "
                       f"LIKE bank_analytics_db.{table}")
    payment_columns = (
        "payment_record_id", "source_revision", "loaded_at", "platform_id",
        "merchant_id", "pg_id", "payment_id", "order_id", "payment_amount",
        "cancel_amount", "payment_status", "payment_method", "payment_at",
        "canceled_at", "payment_date", "industry", "card_issuer", "card_type",
        "card_owner_type", "card_amount_krw", "installment_months",
        "is_interest_free", "easy_pay_provider", "easy_pay_funding_type",
        "easy_pay_amount_krw", "easy_pay_discount_amount_krw",
    )
    payments = [
        (1, 1, NOW, "PL1", "M1", "PG", "P1", "O1", 100, 0, "APPROVED",
         "CARD", datetime(2026, 10, 1, 1), None, date(2026, 10, 1), "TRAVEL",
         "WOORI", "CREDIT", "PERSONAL", 100, 0, 0, None, None, None, None),
        (2, 1, NOW, "PL1", "M1", "PG", "P2", "O2", 200, 200, "CANCELED",
         "EASY_PAY", datetime(2026, 10, 2, 11), datetime(2026, 10, 2, 16),
         date(2026, 10, 2), "TRAVEL", "OTHER", "DEBIT", "CORPORATE", 200,
         3, 1, "PAY_A", "CARD", 0, 0),
        (3, 1, NOW, "PL1", "M1", "PG", "P3", "O3", 50, 0, "APPROVED",
         "CARD", datetime(2026, 9, 1, 1), None, date(2026, 9, 1), "TRAVEL",
         "WOORI", "CREDIT", "PERSONAL", 50, 0, 0, None, None, None, None),
        (4, 1, NOW, "PL2", "M2", "PG", "P4", "O4", 300, 0, "APPROVED",
         "ACCOUNT", datetime(2026, 10, 4, 3), None, date(2026, 10, 4), "FOOD",
         None, None, None, None, None, None, None, None, None, None),
    ]
    cols = ",".join(f"`{name}`" for name in payment_columns)
    marks = ",".join(["%s"] * len(payment_columns))
    cursor.executemany(
        f"INSERT INTO bank_analytics_db.tmp_stats_analytics_payment ({cols}) VALUES ({marks})",
        payments,
    )
    settlement_columns = (
        "payout_id", "seller_settlement_item_id", "payment_record_id",
        "platform_id", "merchant_id", "industry", "recipient_type",
        "scheduled_amount", "paid_amount", "approved_at", "scheduled_at",
        "completed_at", "payout_status", "transfer_status", "approval_mode", "loaded_at",
    )
    settlements = [
        (1, 1, 1, "PL1", "M1", "TRAVEL", "MERCHANT", 80, 80,
         datetime(2026, 10, 1, 0), datetime(2026, 10, 1, 1),
         datetime(2026, 10, 5, 1), "PAID", "SUCCEEDED", "AUTO", NOW),
        (2, 1, 1, "PL1", "M1", "TRAVEL", "PLATFORM", 20, 20,
         datetime(2026, 10, 1, 0), datetime(2026, 10, 1, 1),
         datetime(2026, 10, 5, 1), "PAID", "SUCCEEDED", "AUTO", NOW),
        (3, 2, 2, "PL1", "M1", "TRAVEL", "MERCHANT", 150, 0,
         datetime(2026, 10, 2, 0), datetime(2026, 10, 2, 1),
         None, "HELD", None, "MANUAL", NOW),
    ]
    cols = ",".join(f"`{name}`" for name in settlement_columns)
    marks = ",".join(["%s"] * len(settlement_columns))
    cursor.executemany(
        f"INSERT INTO bank_analytics_db.tmp_stats_analytics_settlement ({cols}) "
        f"VALUES ({marks})", settlements,
    )
    deposit_columns = (
        "deposit_id", "platform_id", "pg_id", "fund_account_id",
        "external_deposit_id", "bank_transaction_ref", "deposit_amount",
        "reserved_amount", "paid_amount", "returned_amount", "deposit_status",
        "reconciliation_status", "deposited_at", "unsettled_amount",
        "available_amount", "loaded_at",
    )
    deposits = [
        (1, "PL1", "PG", 1, "D1", "R1", 300, 0, 100, 0, "SUCCEEDED",
         "MATCHED", datetime(2026, 10, 1, 1), 200, 200, NOW),
        (2, "PL1", "PG", 1, "D2", "R2", 200, 0, 0, 0, "SUCCEEDED",
         "PENDING", datetime(2026, 10, 1, 1), 200, None, NOW),
    ]
    cols = ",".join(f"`{name}`" for name in deposit_columns)
    marks = ",".join(["%s"] * len(deposit_columns))
    cursor.executemany(
        f"INSERT INTO bank_analytics_db.tmp_stats_analytics_deposit ({cols}) "
        f"VALUES ({marks})", deposits,
    )


@unittest.skipUnless(os.getenv("STATISTICS_MYSQL_INTEGRATION") == "1",
                     "MySQL 통계 연동 테스트 비활성")
class StatisticsMySqlTests(unittest.TestCase):
    # 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 합성 결제·정산·입금으로 집계 기준과 API용 시계열 결과를 검증한다.
    def test_all_metrics_and_cross_analysis(self):
        with connect() as connection:
            with connection.cursor() as cursor:
                seed(cursor)
            stats = Statistics(TemporaryConnection(connection))
            period = Period(date(2026, 10, 1), date(2026, 10, 31))
            overview = stats.payment_overview(period)
            self.assertEqual((overview["transaction_count"], overview["approved_amount"],
                              overview["canceled_count"], overview["canceled_amount"]),
                             (3, Decimal(600), 1, Decimal(200)))
            self.assertEqual(overview["average_payment_amount"], Decimal(200))
            self.assertEqual(overview["cancel_count_rate"], Decimal(1) / 3)
            self.assertEqual(stats.payment_growth(period)["approved_amount_growth"],
                             Decimal(11))
            for grain, expected in (("day", 3), ("week", 1),
                                    ("month", 1), ("quarter", 1)):
                with self.subTest(grain=grain):
                    series = stats.payment_series(period, grain)
                    self.assertEqual(len(series), expected)
                    if grain != "day":
                        expected_start = (date(2026, 9, 28) if grain == "week"
                                          else date(2026, 10, 1))
                        self.assertEqual(series[0]["period_start"], expected_start)
            canceled = stats.cancellation_series(period)[0]
            self.assertEqual(canceled["period_start"], date(2026, 10, 3))
            self.assertEqual(canceled["canceled_amount"], Decimal(200))
            self.assertEqual(len(stats.industry_trend(period)), 2)
            self.assertEqual(len(stats.platform_performance(period)), 2)
            self.assertEqual(len(stats.merchant_performance(period)), 2)
            self.assertEqual(len(stats.cross_analysis(
                period, ("industry", "card_issuer", "payment_method", "hour")
            )), 3)
            self.assertEqual(sum(row["transaction_count"] for row in
                                 stats.payment_patterns(period)["weekday"]), 3)
            settlement = stats.settlement_summary(period)
            self.assertEqual(settlement["scheduled"]["scheduled_amount"], Decimal(250))
            self.assertEqual(settlement["scheduled"]["held_amount"], Decimal(150))
            self.assertEqual(settlement["completed"]["paid_amount"], Decimal(100))
            self.assertEqual(settlement["completed"]["platform_fee_paid_amount"],
                             Decimal(20))
            series = stats.settlement_series(period, "month")
            self.assertEqual(series["scheduled"][0]["scheduled_count"], 3)
            self.assertEqual(series["completed"][0]["paid_amount"], Decimal(100))
            deposits = stats.deposit_summary(period)
            self.assertEqual(deposits["deposited_amount"], Decimal(500))
            self.assertEqual(deposits["matched_available_amount"], Decimal(200))
            self.assertEqual(stats.deposit_by_pg(period)[0]["deposit_amount"], Decimal(500))
            issuer = stats.issuer_share(period)
            self.assertEqual(issuer["known_issuer_count"], 2)
            self.assertEqual(issuer["issuers"][-1]["count_share"], Decimal(1) / 2)
            self.assertEqual(stats.woori_by_industry(period)[0]["count_share"],
                             Decimal(1) / 2)
            self.assertEqual(stats.woori_summary(period)["overall"]["card_amount"],
                             Decimal(100))
            self.assertEqual(stats.card_comparison(period)["card_type"]["known_count"], 2)
            self.assertEqual(stats.installment_analysis(period)["known_installment_count"], 2)
            easy_pay = stats.easy_pay_analysis(period)
            self.assertEqual(easy_pay["easy_pay_count"], 1)
            self.assertEqual(easy_pay["providers"][0]["known_easy_pay_amount"],
                             Decimal(0))
            self.assertIsNone(stats.refund_rate(period)["rate"])

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 빈 기간과 정보계 차원 필터의 결과를 검증한다.
    def test_empty_period_and_filters(self):
        with connect() as connection:
            with connection.cursor() as cursor:
                seed(cursor)
            stats = Statistics(TemporaryConnection(connection))
            empty = Period(date(2027, 1, 1), date(2027, 1, 31))
            overview = stats.payment_overview(empty)
            self.assertEqual(overview["transaction_count"], 0)
            self.assertIsNone(overview["approved_amount"])
            self.assertIsNone(overview["cancel_count_rate"])
            self.assertEqual(stats.payment_series(empty), [])
            self.assertEqual(stats.issuer_share(empty)["issuers"], [])
            filtered = Period(date(2026, 10, 1), date(2026, 10, 31),
                              industry="TRAVEL", platform_id="PL1", merchant_id="M1")
            self.assertEqual(stats.payment_overview(filtered)["transaction_count"], 2)
