# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 개발용 격리 스키마에 Mock 수신 데이터를 재현하고 기존 ETL 및 통계를 검증한다.
"""운영 테이블을 수정하지 않는 Mock 통합 검증 전용 도구."""

from datetime import datetime, timezone
import json

from analytics.db import connect
from analytics import etl


SCHEMA = "analytics_mock_validation"
COPIES = {
    "interface_message": "bank_interface_db",
    "interface_pg_payment": "bank_interface_db",
    "interface_platform_order": "bank_interface_db",
    "interface_platform": "bank_interface_db",
    "analytics_payment": "bank_analytics_db",
    "analytics_settlement": "bank_analytics_db",
    "analytics_deposit": "bank_analytics_db",
    "analytics_merchant_daily": "bank_analytics_db",
}


class ValidationCursor:
    def __init__(self, cursor):
        self.cursor = cursor

    def __enter__(self):
        self.cursor.__enter__()
        return self

    def __exit__(self, *args):
        return self.cursor.__exit__(*args)

    def _rewrite(self, sql):
        for original in ("bank_interface_db", "bank_analytics_db"):
            sql = sql.replace(original + ".", SCHEMA + ".")
        return sql

    def execute(self, sql, params=None):
        return self.cursor.execute(self._rewrite(sql), params)

    def executemany(self, sql, params):
        return self.cursor.executemany(self._rewrite(sql), params)

    def fetchall(self):
        return self.cursor.fetchall()

    def fetchone(self):
        return self.cursor.fetchone()


class ValidationConnection:
    def __init__(self, connection):
        self.connection = connection

    def cursor(self):
        return ValidationCursor(self.connection.cursor())

    def begin(self):
        return self.connection.begin()

    def commit(self):
        return self.connection.commit()

    def rollback(self):
        return self.connection.rollback()


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 기존 대외계 및 정보계 정의를 복사해 독립적인 검증 테이블을 준비한다.
def prepare(connection):
    with connection.cursor() as cursor:
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{SCHEMA}` CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_bin")
        for table, source in COPIES.items():
            cursor.execute(f"CREATE TABLE IF NOT EXISTS `{SCHEMA}`.`{table}` LIKE `{source}`.`{table}`")
    connection.commit()


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 원천 거래의 식별자와 금액을 보존하며 검증용 대외계 전문·결제·주문을 멱등 적재한다.
def receive(connection):
    with connection.cursor() as cursor:
        cursor.execute("""SELECT t.*, m.platform_code, m.platform_ref, m.pg_merchant_id
            FROM pg_db.pg_transaction t JOIN pg_db.pg_merchant m
              ON m.merchant_key=t.merchant_key ORDER BY t.transaction_id""")
        payments = cursor.fetchall()
        cursor.execute("""SELECT t.*, c.platform_code, c.platform_id,
                   s.merchant_code, s.account_snapshot FROM platform_db.platform_trade t
            JOIN platform_db.platform_company c ON c.platform_key=t.platform_key
            JOIN platform_db.platform_seller s ON s.seller_id=t.seller_id
            ORDER BY t.trade_id""")
        orders = cursor.fetchall()
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        for row in orders:
            payload = json.dumps({"trade_id": row["trade_id"]})
            cursor.execute(f"""INSERT INTO `{SCHEMA}`.interface_message
                (message_id,direction,peer_type,peer_id,message_type,external_id,payload,payload_hash,status,created_at)
                VALUES (%s,'IN','PLATFORM',%s,'PLATFORM_ORDER',%s,%s,SHA2(%s,256),'PROCESSED',%s)
                ON DUPLICATE KEY UPDATE payload=VALUES(payload),payload_hash=VALUES(payload_hash)""",
                (row["trade_id"], row["platform_code"], row["order_id"], payload, payload, now))
            cursor.execute(f"""INSERT INTO `{SCHEMA}`.interface_platform_order
                (order_record_id,source_message_id,platform_id,order_id,merchant_id,pg_id,
                 pg_payment_id,order_amount_krw,canceled_amount_krw,currency,order_status,
                 service_completed_at,contract_snapshot,account_snapshot,source_revision,
                 completion_event,hold_status,ordered_at,cancel_status)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,'KRW',%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON DUPLICATE KEY UPDATE order_amount_krw=VALUES(order_amount_krw),
                  source_revision=VALUES(source_revision),hold_status=VALUES(hold_status)""",
                (row["trade_id"],row["trade_id"],row["platform_code"],row["order_id"],
                 row["merchant_code"],row["pg_id"],row["pg_payment_id"],row["amount_krw"],
                 row["amount_krw"] if row["status"] == "CANCELED" else 0,
                 row["status"],row["service_completed_at"],row["contract_snapshot"],
                 row["account_snapshot"],row["source_revision"],row["completion_event"],
                 row["hold_status"],row["created_at"],row["cancel_status"]))
        for row in payments:
            attrs = json.loads(row["source_attributes"]) if row["source_attributes"] else None
            payload = json.dumps({"source_attributes": attrs})
            message_id = 1000000 + row["transaction_id"]
            cursor.execute(f"""INSERT INTO `{SCHEMA}`.interface_message
                (message_id,direction,peer_type,peer_id,message_type,external_id,payload,payload_hash,status,created_at)
                VALUES (%s,'IN','PG',%s,'PG_PAYMENT',%s,%s,SHA2(%s,256),'PROCESSED',%s)
                ON DUPLICATE KEY UPDATE payload=VALUES(payload),payload_hash=VALUES(payload_hash)""",
                (message_id,row["pg_id"],row["payment_id"],payload,payload,now))
            cursor.execute(f"""INSERT INTO `{SCHEMA}`.interface_pg_payment
                (payment_record_id,source_message_id,pg_id,payment_id,platform_id,merchant_id,
                 order_id,pg_merchant_id,amount_krw,cancel_amount_krw,pg_fee_krw,currency,
                 payment_status,approved_at,canceled_at,source_revision)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,0,'KRW',%s,%s,%s,%s)
                ON DUPLICATE KEY UPDATE amount_krw=VALUES(amount_krw),
                  source_revision=VALUES(source_revision),source_message_id=VALUES(source_message_id)""",
                (row["transaction_id"],message_id,row["pg_id"],row["payment_id"],
                 row["platform_code"],row["merchant_ref"],row["order_ref"],
                 row["pg_merchant_id"],row["amount_krw"],
                 row["amount_krw"] if row["status"] == "CANCELED" else 0,
                 row["status"],row["approved_at"],row["canceled_at"],row["source_revision"]))
    connection.commit()
    return {"pg": len(payments), "platform": len(orders)}


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 격리된 대외계 행에 기존 ETL을 실행하고 적재 건수를 반환한다.
def run():
    with connect() as connection:
        prepare(connection)
        source_counts = receive(connection)
        result = etl.run(ValidationConnection(connection))
        return {"source": source_counts, "etl": result}


if __name__ == "__main__":
    print(run())
