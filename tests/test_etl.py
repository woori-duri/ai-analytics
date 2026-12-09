# 담당자: 최윤하 | 날짜: 2026-12-09 | 기능: 합성 은행 거래와 가짜 연결로 ETL 검증·UPSERT·롤백을 재현한다.
"""실제 대외계 적재 없이 실행하는 ETL 테스트."""

import json
from datetime import datetime, timedelta
from decimal import Decimal
import unittest

from analytics.etl import (
    aggregate_daily, daily_changes, run, separate_live_keys, transform,
    transform_deposits, transform_payments,
    transform_settlements,
)


NOW = datetime(2026, 11, 30, 1, 0)


# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 테스트 전용 결제·주문·인터페이스 행을 생성한다.
def payment_row(**changes):
    row = {
        "payment_record_id": 1, "source_message_id": 10, "pg_id": "PG-A",
        "payment_id": "PAY-1", "platform_id": "PL-A", "merchant_id": "M-A",
        "order_id": "ORDER-1", "amount_krw": Decimal(1000),
        "cancel_amount_krw": Decimal(0), "currency": "KRW",
        "payment_status": "APPROVED", "approved_at": NOW, "canceled_at": None,
        "source_revision": 1, "payload": json.dumps({"source_attributes": {
            "payment_method": "CARD", "card_issuer": "TEST",
            "card_amount_krw": 1000, "installment_months": 0,
            "is_interest_free": False, "is_synthetic": True}}),
        "order_record_id": 2, "order_merchant_id": "M-A",
        "order_pg_id": "PG-A", "order_payment_id": "PAY-1",
        "order_amount_krw": Decimal(1000), "canceled_amount_krw": Decimal(0),
        "order_currency": "KRW", "order_revision": 1,
        "service_completed_at": None, "industry": "TEST",
    }
    row.update(changes)
    return row


# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 테스트 전용 지급 지시와 이체 결과를 생성한다.
def payout_row(**changes):
    row = {"payout_id": 3, "seller_settlement_item_id": 4,
           "payment_record_id": 1, "platform_id": "PL-A", "merchant_id": "M-A",
           "industry": "TEST", "recipient_type": "MERCHANT", "contract_id": 5,
           "amount": Decimal(900), "approved_at": NOW, "scheduled_at": NOW,
           "completed_at": NOW, "status": "PAID", "transfer_status": "SUCCEEDED",
           "transfer_amount": Decimal(900), "attempt_count": 1,
           "failure_reason": None, "approval_mode": "AUTO",
           "platform_payout_amount": Decimal(100),
           "seller_settlement_amount": Decimal(900)}
    row.update(changes)
    return row


# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 테스트 전용 계정계 입금 행을 생성한다.
def deposit_row(**changes):
    row = {"deposit_id": 6, "platform_id": "PL-A", "pg_id": "PG-A",
           "account_id": 7, "external_deposit_id": "DEP-1",
           "bank_transaction_ref": "BANK-1", "amount": Decimal(1000),
           "reserved_amount": Decimal(100), "paid_amount": Decimal(800),
           "returned_amount": Decimal(0), "payment_count": 1,
           "deposit_status": "SUCCEEDED", "reconciliation_status": "MATCHED",
           "deposited_at": NOW}
    row.update(changes)
    return row


class FakeCursor:
    def __init__(self, source, fail_write=False):
        self.source = source
        self.fail_write = fail_write
        self.last_query = ""
        self.writes = []
        self.previous = {}
        self.acquired = 1

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, query):
        self.last_query = query

    def fetchone(self):
        return {"acquired": self.acquired}

    def fetchall(self):
        if self.last_query.startswith("SELECT * FROM bank_analytics_db."):
            return self.previous.get(self.last_query.split("`")[1], [])
        if "SELECT p.*, m.payload" in self.last_query:
            return self.source["payments"]
        if "SELECT p.*, s.contract_id" in self.last_query:
            return self.source["payouts"]
        return self.source["deposits"]

    def executemany(self, query, values):
        if self.fail_write:
            raise RuntimeError("write failed")
        self.writes.append((query, values))


class FakeConnection:
    def __init__(self, source, fail_write=False):
        self.fake_cursor = FakeCursor(source, fail_write)
        self.committed = False
        self.rolled_back = False

    def begin(self):
        pass

    def cursor(self):
        return self.fake_cursor

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True


class EtlTests(unittest.TestCase):
    def setUp(self):
        self.source = {"payments": [payment_row()],
                       "payouts": [payout_row()], "deposits": [deposit_row()]}

    def test_full_pipeline_and_repeatable_upsert(self):
        for _ in range(2):
            conn = FakeConnection(self.source)
            self.assertEqual(run(conn), {"payments": 1, "settlements": 1,
                                         "deposits": 1, "merchant_daily": 1})
            self.assertTrue(conn.committed)
            self.assertEqual(len(conn.fake_cursor.writes), 4)
            self.assertTrue(all("ON DUPLICATE KEY UPDATE" in q
                                for q, _ in conn.fake_cursor.writes))
        payment = transform_payments(self.source["payments"], NOW)[0]
        settlement = transform_settlements(self.source["payouts"], {1}, NOW)[0]
        daily = aggregate_daily([payment], [settlement], NOW)[0]
        self.assertEqual((daily["gross_sales"], daily["merchant_paid_amount"],
                          daily["platform_fee_amount"], daily["outstanding_amount"]),
                         (Decimal(1000), Decimal(900), Decimal(0), None))
        self.assertEqual(payment["card_issuer"], "TEST")
        self.assertEqual(payment["installment_months"], 0)
        self.assertIs(payment["is_interest_free"], False)

    def test_absent_attributes_remain_null(self):
        payment = transform_payments(
            [payment_row(payload=json.dumps({"source_attributes": {}}))], NOW
        )[0]
        self.assertIsNone(payment["card_issuer"])
        self.assertIsNone(payment["is_interest_free"])

    def test_payment_without_order_keeps_nullable_merchant(self):
        payment = transform_payments([payment_row(
            order_record_id=None, order_merchant_id=None,
            order_amount_krw=None, canceled_amount_krw=None,
            order_revision=None, order_currency=None, order_pg_id=None,
            order_payment_id=None
        )], NOW)[0]
        self.assertIsNone(payment["merchant_id"])
        self.assertIsNone(payment["order_revision"])
        self.assertEqual(json.loads(payment["source_lineage"])["order_match_status"],
                         "MISSING")
        self.assertEqual(aggregate_daily([payment], [], NOW), [])

    def test_order_mismatch_preserves_payment_without_merchant_attribution(self):
        for change in ({"order_amount_krw": Decimal(999)},
                       {"order_pg_id": "OTHER"},
                       {"order_payment_id": "OTHER"}):
            with self.subTest(change=change):
                payment = transform_payments([payment_row(**change)], NOW)[0]
                self.assertEqual(payment["payment_amount"], Decimal(1000))
                self.assertIsNone(payment["merchant_id"])
                self.assertEqual(
                    json.loads(payment["source_lineage"])["order_match_status"],
                    "MISMATCHED"
                )
                self.assertEqual(aggregate_daily([payment], [], NOW), [])

    def test_source_lineage_excludes_unapproved_attributes(self):
        payload = {"source_attributes": {"source_lineage": {
            "dataset_id": "TEST", "row_id": 1, "customer_ref": "DO_NOT_COPY"}}}
        payment = transform_payments([payment_row(payload=json.dumps(payload))], NOW)[0]
        lineage = json.loads(payment["source_lineage"])
        self.assertEqual(lineage["upstream"], {"dataset_id": "TEST", "row_id": 1})

    def test_easy_pay_preserves_explicit_zero_and_false(self):
        payload = {"source_attributes": {
            "payment_method": "EASY_PAY", "easy_pay_provider": "TEST_PAY",
            "easy_pay_funding_type": "CARD", "easy_pay_amount_krw": 0,
            "easy_pay_discount_amount_krw": 0, "card_amount_krw": 1000,
            "use_card_point": False}}
        payment = transform_payments([payment_row(payload=json.dumps(payload))], NOW)[0]
        self.assertEqual(payment["easy_pay_amount_krw"], 0)
        self.assertEqual(payment["easy_pay_discount_amount_krw"], 0)
        self.assertIs(payment["use_card_point"], False)

    def test_seoul_event_dates_and_completed_platform_payment(self):
        approved = datetime(2026, 11, 30, 18, 0)
        canceled = approved + timedelta(days=1)
        source = payment_row(approved_at=approved, canceled_at=canceled,
                             cancel_amount_krw=Decimal(1000),
                             canceled_amount_krw=Decimal(1000),
                             payment_status="CANCELED")
        second = payment_row(payment_record_id=2, payment_id="PAY-2",
                             order_id="ORDER-2", order_record_id=3,
                             order_payment_id="PAY-2", approved_at=approved)
        payment, paid_payment = transform_payments([source, second], NOW)
        merchant = transform_settlements([payout_row(
            payment_record_id=2, completed_at=canceled
        )], {1, 2}, NOW)[0]
        platform = transform_settlements([payout_row(
            payout_id=8, payment_record_id=2, recipient_type="PLATFORM", amount=Decimal(100),
            transfer_amount=Decimal(100), completed_at=canceled
        )], {1, 2}, NOW)[0]
        daily = {item["stat_date"]: item for item in aggregate_daily(
            [payment, paid_payment], [merchant, platform], NOW
        )}
        self.assertEqual(str(payment["payment_date"]), "2026-12-01")
        self.assertEqual(daily[payment["payment_date"]]["gross_sales"], Decimal(2000))
        following_day = canceled.date() + timedelta(days=1)
        self.assertEqual(daily[following_day]["cancel_amount"], Decimal(1000))
        self.assertEqual(daily[following_day]["merchant_paid_amount"], Decimal(900))
        self.assertEqual(daily[following_day]["platform_fee_amount"], Decimal(100))

    def test_pending_deposit_has_no_available_balance(self):
        pending = transform_deposits([deposit_row(
            deposit_status="PENDING", reconciliation_status="PENDING",
            reserved_amount=Decimal(0), paid_amount=Decimal(0), payment_count=0,
            deposited_at=None
        )], NOW)[0]
        self.assertIsNone(pending["payment_count"])
        self.assertIsNone(pending["unsettled_amount"])
        self.assertIsNone(pending["available_amount"])

    def test_empty_sources_are_safe(self):
        conn = FakeConnection({"payments": [], "payouts": [], "deposits": []})
        self.assertEqual(run(conn)["payments"], 0)
        self.assertEqual(conn.fake_cursor.writes, [])

    def test_missing_duplicate_and_amount_mismatch_rollback(self):
        cases = [
            {"payments": [payment_row(payload=None)]},
            {"payments": [payment_row(), payment_row()]},
            {"payments": [payment_row(amount_krw=Decimal(-1))]},
            {"payments": [payment_row(payload='[]')]},
            {"payments": [payment_row(payload='not-json')]},
            {"payments": [payment_row(payload='{"source_attributes": []}')]},
            {"deposits": [deposit_row(reserved_amount=Decimal(300))]},
            {"deposits": [deposit_row(), deposit_row(deposit_id=7)]},
            {"payouts": [payout_row(payment_record_id=999)]},
            {"payouts": [payout_row(merchant_id="OTHER")]},
            {"payouts": [payout_row(seller_settlement_amount=Decimal(800))]},
        ]
        for change in cases:
            with self.subTest(change=change):
                source = dict(self.source, **change)
                conn = FakeConnection(source)
                with self.assertRaises(ValueError):
                    run(conn)
                self.assertTrue(conn.rolled_back)
                self.assertFalse(conn.committed)

    def test_live_collision_and_daily_changes(self):
        previous = transform(self.source, NOW)
        separate_live_keys(previous)
        cursor = FakeCursor(self.source)
        cursor.previous = previous
        repeat = transform(self.source, NOW)
        separate_live_keys(repeat)
        self.assertEqual(daily_changes(cursor, repeat, NOW), [])

        canceled_at = NOW + timedelta(days=1)
        source = dict(
            self.source,
            payments=[payment_row(payment_id="WD-MOCK-000001",
                                  order_payment_id="WD-MOCK-000001",
                                  payment_status="CANCELED", canceled_at=canceled_at,
                                  order_revision=2, source_revision=2,
                                  cancel_amount_krw=1000, canceled_amount_krw=1000)],
            payouts=[payout_row(transfer_status="FAILED", completed_at=None)],
            deposits=[deposit_row(bank_transaction_ref="WD-BANK-000001")],
        )
        rows = transform(source, NOW)
        separate_live_keys(rows)
        payment = rows["analytics_payment"][0]
        self.assertEqual(payment["payment_record_id"], -1)
        self.assertEqual(rows["analytics_settlement"][0]["payment_record_id"], -1)
        self.assertTrue(payment["payment_id"].startswith("WD-LIVE-"))
        self.assertTrue(rows["analytics_deposit"][0]["bank_transaction_ref"].startswith("WD-LIVE-"))
        changes = {row["stat_date"]: row for row in daily_changes(cursor, rows, NOW)}
        self.assertEqual(changes[NOW.date()]["merchant_paid_amount"], -900)
        self.assertEqual(changes[canceled_at.date()]["cancel_amount"], 1000)
        self.assertEqual(changes[canceled_at.date()]["net_sales"], -1000)

    def test_concurrent_run_skips_writes(self):
        connection = FakeConnection(self.source)
        connection.fake_cursor.acquired = 0
        self.assertIsNone(run(connection))
        self.assertEqual(connection.fake_cursor.writes, [])
        self.assertFalse(connection.committed)

    def test_write_failure_rolls_back(self):
        conn = FakeConnection(self.source, fail_write=True)
        with self.assertRaises(RuntimeError):
            run(conn)
        self.assertTrue(conn.rolled_back)


if __name__ == "__main__":
    unittest.main()
