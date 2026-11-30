# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 은행 내부 거래를 검증·통합하여 정보계 분석 테이블에 원자적으로 적재한다.
"""은행 내부 스키마만 참조하는 재실행 가능한 ETL."""

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json

from analytics.db import connect


QUERIES = {
    "payments": """
        SELECT p.*, m.payload, o.order_record_id, o.merchant_id AS order_merchant_id,
               o.pg_id AS order_pg_id, o.pg_payment_id AS order_payment_id,
               o.order_amount_krw, o.canceled_amount_krw, o.currency AS order_currency,
               o.source_revision AS order_revision, o.service_completed_at,
               o.contract_snapshot, o.account_snapshot, i.industry_code AS industry
        FROM bank_interface_db.interface_pg_payment p
        LEFT JOIN bank_interface_db.interface_message m ON m.message_id=p.source_message_id
        LEFT JOIN bank_interface_db.interface_platform_order o
          ON o.platform_id=p.platform_id AND o.order_id=p.order_id
        LEFT JOIN bank_settlement_db.platform pl ON pl.platform_code=p.platform_id
        LEFT JOIN bank_settlement_db.industry i ON i.industry_id=pl.industry_id
        ORDER BY p.payment_record_id
    """,
    "payouts": """
        SELECT p.*, s.contract_id, s.approved_at, s.approval_mode,
               s.platform_fee_amount, s.seller_settlement_amount,
               r.pg_payment_id AS payment_record_id, pl.platform_code AS platform_id,
               m.merchant_code AS merchant_id, i.industry_code AS industry,
               t.status AS transfer_status, t.amount AS transfer_amount,
               t.attempt_count, t.failure_reason, t.completed_at
        FROM bank_settlement_db.settlement_payout_instruction p
        JOIN bank_settlement_db.seller_settlement_items s
          ON s.seller_settlement_item_id=p.seller_settlement_item_id
        JOIN bank_settlement_db.trade_reconciliations r
          ON r.trade_reconciliation_id=s.trade_reconciliation_id
        JOIN bank_settlement_db.settlement_request sr ON sr.request_id=s.request_id
        JOIN bank_settlement_db.platform pl ON pl.platform_id=sr.platform_id
        LEFT JOIN bank_settlement_db.merchant m ON m.merchant_id=s.merchant_id
        LEFT JOIN bank_settlement_db.industry i ON i.industry_id=pl.industry_id
        LEFT JOIN bank_core_db.core_transfer t ON t.payout_id=p.payout_id
        ORDER BY p.payout_id
    """,
    "deposits": """
        SELECT d.*, pl.platform_code AS platform_id,
               COUNT(DISTINCT p.payment_record_id) AS payment_count
        FROM bank_core_db.core_deposit d
        LEFT JOIN bank_interface_db.interface_platform ip
          ON ip.fund_account_id=d.account_id AND ip.pg_id=d.pg_id
        LEFT JOIN bank_settlement_db.platform pl ON pl.platform_id=ip.platform_id
        LEFT JOIN bank_interface_db.interface_pg_payment p ON p.deposit_id=d.deposit_id
        GROUP BY d.deposit_id
        ORDER BY d.deposit_id
    """,
}

KEYS = {
    "analytics_payment": "payment_record_id",
    "analytics_settlement": "payout_id",
    "analytics_deposit": "deposit_id",
    "analytics_merchant_daily": ("platform_id", "merchant_id", "stat_date"),
}

SEOUL_OFFSET = timedelta(hours=9)


# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 인터페이스 JSON 값의 구조와 형식을 확인하고 분석 필드를 추출한다.
def parse_payload(value):
    if value is None:
        return {}
    data = json.loads(value) if isinstance(value, (str, bytes)) else value
    if not isinstance(data, dict):
        raise ValueError("인터페이스 payload는 JSON 객체여야 합니다")
    return data


# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 대외계 전문 안의 PG 원천 결제 속성을 객체 형태로 추출한다.
def source_attributes(payload):
    attributes = payload.get("source_attributes")
    if attributes is None:
        return {}
    return parse_payload(attributes)


# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 정수 원화 금액을 검증하여 음수·소수·누락을 차단한다.
def amount(value, name):
    if value is None:
        raise ValueError(f"{name} 누락")
    result = Decimal(str(value))
    if not result.is_finite() or result < 0 or result != result.to_integral_value():
        raise ValueError(f"{name} 금액 오류")
    return result


# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: DB에 저장된 UTC 거래 시각을 서울 기준 통계 날짜로 변환한다.
def seoul_date(value):
    if value is None:
        raise ValueError("거래 시각 누락")
    return (value + SEOUL_OFFSET).date()


# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 원천 결제를 검증하고 주문 일치 여부에 따라 입점사 귀속을 결정한다.
def transform_payments(rows, loaded_at):
    result = []
    seen_ids, seen_business = set(), set()
    for row in rows:
        key = (row["pg_id"], row["payment_id"])
        if row["payment_record_id"] in seen_ids or key in seen_business:
            raise ValueError(f"결제 중복: {key}")
        seen_ids.add(row["payment_record_id"])
        seen_business.add(key)
        if row.get("payload") is None:
            raise ValueError(f"결제 원천 누락: {key}")
        gross = amount(row["amount_krw"], "결제")
        canceled = amount(row["cancel_amount_krw"], "결제 취소")
        if canceled > gross or row["currency"] != "KRW":
            raise ValueError(f"결제 금액 또는 통화 오류: {key}")
        has_order = row.get("order_record_id") is not None
        order_matched = has_order and (
            gross == amount(row["order_amount_krw"], "주문")
            and canceled == amount(row["canceled_amount_krw"], "주문 취소")
            and row["order_currency"] == "KRW"
            and row["pg_id"] == row["order_pg_id"]
            and (row.get("order_payment_id") is None
                 or row["payment_id"] == row["order_payment_id"])
            and (not row.get("merchant_id")
                 or row["merchant_id"] == row["order_merchant_id"])
        )
        if canceled and row.get("canceled_at") is None:
            raise ValueError(f"결제 취소 시각 누락: {key}")
        payload = parse_payload(row["payload"])
        attributes = source_attributes(payload)
        method = attributes.get("payment_method")
        if isinstance(method, dict):
            method = method.get("type")
        upstream_lineage = attributes.get("source_lineage")
        if upstream_lineage is not None and not isinstance(upstream_lineage, dict):
            raise ValueError(f"결제 원천 계보 형식 오류: {key}")
        upstream_lineage = upstream_lineage or {}
        lineage = {"payment_record_id": row["payment_record_id"],
                   "order_record_id": row["order_record_id"],
                   "source_message_id": row["source_message_id"],
                   "order_match_status": ("MATCHED" if order_matched else
                                          "MISMATCHED" if has_order else "MISSING"),
                   "upstream": {name: upstream_lineage[name]
                                for name in ("dataset_id", "row_id", "generator_seed",
                                             "is_synthetic") if name in upstream_lineage}}
        card_amount = attributes.get("card_amount_krw")
        easy_amount = attributes.get("easy_pay_amount_krw")
        if card_amount is not None and amount(card_amount, "카드") > gross:
            raise ValueError(f"카드 금액 불일치: {key}")
        if easy_amount is not None and amount(easy_amount, "간편결제") > gross:
            raise ValueError(f"간편결제 금액 불일치: {key}")
        result.append({
            "payment_record_id": row["payment_record_id"], "industry": row.get("industry"),
            "source_lineage": json.dumps(lineage), "source_revision": row["source_revision"],
            "loaded_at": loaded_at, "platform_id": row["platform_id"],
            "merchant_id": row["order_merchant_id"] if order_matched else None,
            "pg_id": row["pg_id"],
            "payment_id": row["payment_id"], "order_id": row["order_id"],
            "payment_amount": gross, "cancel_amount": canceled,
            "payment_status": row["payment_status"], "payment_method": method,
            "card_issuer": attributes.get("card_issuer"),
            "card_acquirer": attributes.get("card_acquirer"),
            "card_type": attributes.get("card_type"),
            "card_owner_type": attributes.get("card_owner_type"),
            "installment_months": attributes.get("installment_months"),
            "is_interest_free": attributes.get("is_interest_free"),
            "interest_payer": attributes.get("interest_payer"),
            "card_amount_krw": card_amount,
            "use_card_point": attributes.get("use_card_point"),
            "easy_pay_provider": attributes.get("easy_pay_provider"),
            "easy_pay_funding_type": attributes.get("easy_pay_funding_type"),
            "easy_pay_amount_krw": easy_amount,
            "easy_pay_discount_amount_krw": attributes.get("easy_pay_discount_amount_krw"),
            "payment_at": row["approved_at"], "canceled_at": row.get("canceled_at"),
            "payment_date": seoul_date(row["approved_at"]),
            "service_completed_at": row.get("service_completed_at") if order_matched else None,
            "is_synthetic": attributes.get("is_synthetic"),
            "source_dataset_id": attributes.get("source_dataset_id"),
            "order_revision": row.get("order_revision"),
        })
    return result


# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 지급 지시와 계정계 이체를 대조하고 정산 분석 행을 생성한다.
def transform_settlements(rows, payment_ids, loaded_at):
    result, seen = [], set()
    for row in rows:
        key = row["payout_id"]
        if key in seen:
            raise ValueError(f"지급 지시 중복: {key}")
        seen.add(key)
        payment_id = row.get("payment_record_id")
        if payment_id is not None and payment_id not in payment_ids:
            raise ValueError(f"지급 결제 누락: {key}")
        scheduled = amount(row["amount"], "지급 예정")
        if scheduled == 0 or (row.get("transfer_amount") is not None
                              and scheduled != amount(row["transfer_amount"], "이체")):
            raise ValueError(f"지급 금액 불일치: {key}")
        expected_field = ("seller_settlement_amount" if row["recipient_type"] == "MERCHANT"
                          else "platform_fee_amount")
        if row["recipient_type"] not in ("MERCHANT", "PLATFORM") or (
            row.get(expected_field) is not None
            and scheduled != amount(row[expected_field], "정산 계산")
        ):
            raise ValueError(f"지급 계산 금액 불일치: {key}")
        transfer_status = row.get("transfer_status")
        result.append({
            "payout_id": key, "seller_settlement_item_id": row["seller_settlement_item_id"],
            "payment_record_id": payment_id, "platform_id": row.get("platform_id"),
            "merchant_id": row.get("merchant_id"), "industry": row.get("industry"),
            "recipient_type": row["recipient_type"], "contract_id": row.get("contract_id"),
            "scheduled_amount": scheduled,
            "paid_amount": scheduled if transfer_status == "SUCCEEDED" else Decimal(0),
            "approved_at": row["approved_at"], "scheduled_at": row["scheduled_at"],
            "completed_at": row.get("completed_at"), "payout_status": row["status"],
            "transfer_status": transfer_status, "attempt_count": row.get("attempt_count"),
            "failure_reason": row.get("failure_reason"),
            "approval_mode": row["approval_mode"], "loaded_at": loaded_at,
        })
    return result


# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 입금 금액 구성과 중복 식별자를 검증하고 입금 분석 행을 생성한다.
def transform_deposits(rows, loaded_at):
    result, ids, refs = [], set(), set()
    for row in rows:
        key, ref = row["deposit_id"], row["bank_transaction_ref"]
        if key in ids or ref in refs:
            raise ValueError(f"입금 중복: {key}")
        ids.add(key)
        refs.add(ref)
        gross = amount(row["amount"], "입금")
        reserved = amount(row["reserved_amount"], "예약")
        paid = amount(row["paid_amount"], "지급")
        returned = amount(row["returned_amount"], "반환")
        if gross == 0 or reserved + paid + returned > gross:
            raise ValueError(f"입금 금액 불일치: {key}")
        result.append({
            "deposit_id": key,
            "platform_id": row.get("platform_id") if row["reconciliation_status"] == "MATCHED" else None,
            "pg_id": row["pg_id"], "fund_account_id": row["account_id"],
            "external_deposit_id": row["external_deposit_id"],
            "bank_transaction_ref": ref, "deposit_amount": gross,
            "reserved_amount": reserved, "paid_amount": paid,
            "returned_amount": returned,
            "payment_count": row.get("payment_count") if row["reconciliation_status"] == "MATCHED" else None,
            "deposit_status": row["deposit_status"],
            "reconciliation_status": row["reconciliation_status"],
            "deposited_at": row.get("deposited_at"),
            "unsettled_amount": gross - paid - returned if row["deposit_status"] == "SUCCEEDED" else None,
            "available_amount": gross - reserved - paid - returned
            if row["deposit_status"] == "SUCCEEDED" and row["reconciliation_status"] == "MATCHED"
            else None,
            "loaded_at": loaded_at,
        })
    return result


# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 서울 기준 발생일에 결제·취소·성공 지급을 분리하여 입점사 일별 지표를 계산한다.
def aggregate_daily(payments, settlements, loaded_at):
    grouped = defaultdict(lambda: {"gross_sales": Decimal(0), "transaction_count": 0,
                                   "cancel_amount": Decimal(0), "cancel_count": 0,
                                   "merchant_paid_amount": Decimal(0),
                                   "platform_fee_amount": Decimal(0), "settlement_count": 0})
    payment_keys = {}
    for payment in payments:
        if not payment["merchant_id"]:
            continue
        key = (payment["platform_id"], payment["merchant_id"], payment["payment_date"])
        payment_keys[payment["payment_record_id"]] = payment
        item = grouped[key]
        item["industry"] = payment["industry"]
        item["gross_sales"] += payment["payment_amount"]
        item["transaction_count"] += 1
        if payment["cancel_amount"]:
            cancel_key = (payment["platform_id"], payment["merchant_id"],
                          seoul_date(payment["canceled_at"]))
            canceled_item = grouped[cancel_key]
            canceled_item["industry"] = payment["industry"]
            canceled_item["cancel_amount"] += payment["cancel_amount"]
            canceled_item["cancel_count"] += 1
    for settlement in settlements:
        payment = payment_keys.get(settlement["payment_record_id"])
        if payment is None or settlement["transfer_status"] != "SUCCEEDED":
            continue
        if (settlement["platform_id"] != payment["platform_id"]
                or settlement["merchant_id"] != payment["merchant_id"]):
            raise ValueError(f"지급·결제 귀속 불일치: {settlement['payout_id']}")
        key = (payment["platform_id"], payment["merchant_id"],
               seoul_date(settlement["completed_at"]))
        item = grouped[key]
        item["industry"] = payment["industry"]
        if settlement["recipient_type"] == "MERCHANT":
            item["merchant_paid_amount"] += settlement["paid_amount"]
            item["settlement_count"] += 1
        elif settlement["recipient_type"] == "PLATFORM":
            item["platform_fee_amount"] += settlement["paid_amount"]
    result = []
    for (platform, merchant, day), item in grouped.items():
        item.update(platform_id=platform, merchant_id=merchant, stat_date=day,
                    net_sales=item["gross_sales"] - item["cancel_amount"],
                    outstanding_amount=None,
                    loaded_at=loaded_at)
        result.append(item)
    return result


# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 검증된 행을 고유 키 기준으로 삽입하거나 기존 정보계 행을 갱신한다.
def upsert(cursor, table, rows):
    if not rows:
        return
    columns = tuple(column for column in rows[0] if not column.startswith("_"))
    keys = KEYS[table]
    keys = (keys,) if isinstance(keys, str) else keys
    updates = [column for column in columns if column not in keys]
    if table == "analytics_payment":
        updates = [column for column in updates
                   if column not in ("order_revision", "source_revision")]
        updates.extend(("order_revision", "source_revision"))

    def update_value(column):
        if table == "analytics_payment":
            current = "`source_revision`"
            newer = (f"(VALUES(`source_revision`) >= {current} AND "
                     "COALESCE(VALUES(`order_revision`),0) >= COALESCE(`order_revision`,0))")
            if column == "source_revision":
                return "`source_revision`=GREATEST(`source_revision`,VALUES(`source_revision`))"
            return f"`{column}`=IF({newer},VALUES(`{column}`),`{column}`)"
        return f"`{column}`=VALUES(`{column}`)"

    sql = (f"INSERT INTO bank_analytics_db.`{table}` "
           f"({', '.join('`' + col + '`' for col in columns)}) "
           f"VALUES ({', '.join(['%s'] * len(columns))}) ON DUPLICATE KEY UPDATE "
           + ", ".join(update_value(col) for col in updates))
    cursor.executemany(sql, [tuple(row[col] for col in columns) for row in rows])


# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 은행 내부 세 스키마의 원천 행을 같은 트랜잭션에서 조회한다.
def extract(cursor):
    source = {}
    for name, query in QUERIES.items():
        cursor.execute(query)
        source[name] = cursor.fetchall()
    return source


# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 원천 결제·정산·입금 행을 검증해 네 정보계 테이블의 적재 행으로 통합한다.
def transform(source, loaded_at):
    payments = transform_payments(source["payments"], loaded_at)
    settlements = transform_settlements(
        source["payouts"], {item["payment_record_id"] for item in payments}, loaded_at
    )
    deposits = transform_deposits(source["deposits"], loaded_at)
    daily = aggregate_daily(payments, settlements, loaded_at)
    return {
        "analytics_payment": payments,
        "analytics_settlement": settlements,
        "analytics_deposit": deposits,
        "analytics_merchant_daily": daily,
    }


# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 검증된 정보계 행을 외래키 순서에 따라 UPSERT한다.
def load(cursor, rows_by_table):
    for table in KEYS:
        upsert(cursor, table, rows_by_table[table])


# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 동일 스냅샷의 은행 데이터를 읽고 검증 후 정보계 네 테이블을 한 번에 커밋한다.
def run(connection=None):
    own_connection = connection is None
    connection = connection or connect()
    try:
        connection.begin()
        with connection.cursor() as cursor:
            source = extract(cursor)
            loaded_at = datetime.now(timezone.utc).replace(tzinfo=None)
            rows_by_table = transform(source, loaded_at)
            load(cursor, rows_by_table)
        connection.commit()
        return {"payments": len(rows_by_table["analytics_payment"]),
                "settlements": len(rows_by_table["analytics_settlement"]),
                "deposits": len(rows_by_table["analytics_deposit"]),
                "merchant_daily": len(rows_by_table["analytics_merchant_daily"])}
    except Exception:
        connection.rollback()
        raise
    finally:
        if own_connection:
            connection.close()


if __name__ == "__main__":
    print(run())
