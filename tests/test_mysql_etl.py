# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: MySQL 세션 임시 테이블에서 실제 UPSERT·재실행·롤백을 검증한다.
"""ETL_MYSQL_INTEGRATION=1일 때만 실행하는 비영구 MySQL 연동 테스트."""

import os
import unittest
from datetime import datetime
from decimal import Decimal

from analytics.db import connect
from analytics.etl import load, transform, upsert
from test_etl import deposit_row, payment_row, payout_row


TABLES = (
    "analytics_payment", "analytics_settlement", "analytics_deposit",
    "analytics_merchant_daily",
)


class CaptureCursor:
    def __init__(self):
        self.statements = []

    def executemany(self, sql, values):
        self.statements.append((sql, values))


# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 운영용 UPSERT SQL의 대상만 세션 임시 테이블로 바꿔 실행한다.
def execute_on_temporary_table(cursor, table, statement):
    sql, values = statement
    original = f"bank_analytics_db.`{table}`"
    target = f"bank_analytics_db.`tmp_etl_{table}`"
    if original not in sql:
        raise AssertionError(f"적재 SQL 대상 오류: {table}")
    cursor.executemany(sql.replace(original, target, 1), values)


@unittest.skipUnless(os.getenv("ETL_MYSQL_INTEGRATION") == "1", "MySQL 연동 테스트 비활성")
class MySqlEtlTests(unittest.TestCase):
    def test_upsert_repeat_revision_and_rollback(self):
        source = {"payments": [payment_row()],
                  "payouts": [payout_row()], "deposits": [deposit_row()]}
        rows = transform(source, datetime(2026, 11, 30, 1, 0))
        captured = CaptureCursor()
        load(captured, rows)
        with connect() as connection:
            with connection.cursor() as cursor:
                for table in TABLES:
                    cursor.execute(
                        f"CREATE TEMPORARY TABLE bank_analytics_db.tmp_etl_{table} "
                        f"LIKE bank_analytics_db.{table}"
                    )
                for table, statement in zip(TABLES, captured.statements, strict=True):
                    execute_on_temporary_table(cursor, table, statement)
                connection.commit()
                for table, statement in zip(TABLES, captured.statements, strict=True):
                    execute_on_temporary_table(cursor, table, statement)
                connection.commit()
                for table in TABLES:
                    cursor.execute(f"SELECT COUNT(*) AS n FROM bank_analytics_db.tmp_etl_{table}")
                    self.assertEqual(cursor.fetchone()["n"], 1, table)

                older = dict(rows["analytics_payment"][0])
                older["source_revision"] = 0
                older["payment_amount"] = Decimal(1)
                stale_sql = CaptureCursor()
                upsert(stale_sql, "analytics_payment", [older])
                execute_on_temporary_table(
                    cursor, "analytics_payment", stale_sql.statements[0]
                )
                connection.commit()
                cursor.execute(
                    "SELECT payment_amount,source_revision FROM "
                    "bank_analytics_db.tmp_etl_analytics_payment"
                )
                observed = cursor.fetchone()
                self.assertEqual(observed["payment_amount"], Decimal(1000))
                self.assertEqual(observed["source_revision"], 1)

                changed = dict(rows["analytics_payment"][0])
                changed["source_revision"] = 2
                changed["payment_amount"] = Decimal(1200)
                invalid = dict(rows["analytics_settlement"][0])
                invalid["approved_at"] = None
                candidate = CaptureCursor()
                upsert(candidate, "analytics_payment", [changed])
                upsert(candidate, "analytics_settlement", [invalid])
                try:
                    for table, statement in zip(TABLES[:2], candidate.statements, strict=True):
                        execute_on_temporary_table(cursor, table, statement)
                except Exception:
                    connection.rollback()
                else:
                    self.fail("NOT NULL 위반을 감지하지 못했습니다")
                cursor.execute(
                    "SELECT payment_amount,source_revision FROM "
                    "bank_analytics_db.tmp_etl_analytics_payment"
                )
                observed = cursor.fetchone()
                self.assertEqual(observed["payment_amount"], Decimal(1000))
                self.assertEqual(observed["source_revision"], 1)
