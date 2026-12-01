# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 정보계 결제·정산·입금에서 기간별 통계와 시계열 및 교차 지표를 조회한다.
"""정보계 집계 함수. 반환값은 내부 분석 결과이며 HTTP 응답 계약은 아니다."""

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal


GRAINS = {
    "day": "{day}",
    "week": "DATE_SUB({day}, INTERVAL WEEKDAY({day}) DAY)",
    "month": "DATE_SUB({day}, INTERVAL (DAYOFMONTH({day})-1) DAY)",
    "quarter": (
        "DATE_ADD(MAKEDATE(YEAR({day}),1), "
        "INTERVAL ((QUARTER({day})-1)*3) MONTH)"
    ),
}

PAYMENT_DIMENSIONS = {
    "industry": "p.industry",
    "platform_id": "p.platform_id",
    "merchant_id": "p.merchant_id",
    "payment_method": "p.payment_method",
    "card_issuer": "p.card_issuer",
    "card_type": "p.card_type",
    "card_owner_type": "p.card_owner_type",
    "installment_months": "p.installment_months",
    "easy_pay_provider": "p.easy_pay_provider",
    "weekday": "WEEKDAY(DATE_ADD(p.payment_at, INTERVAL 9 HOUR))",
    "hour": "HOUR(DATE_ADD(p.payment_at, INTERVAL 9 HOUR))",
}


@dataclass(frozen=True)
class Period:
    start: date
    end: date
    industry: str | None = None
    platform_id: str | None = None
    merchant_id: str | None = None

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 서울 기준 분석 기간의 날짜 타입과 시작·종료 순서를 검증한다.
    def __post_init__(self):
        if type(self.start) is not date or type(self.end) is not date:
            raise ValueError("분석 기간은 date 값이어야 합니다")
        if self.start > self.end:
            raise ValueError("분석 시작일이 종료일보다 늦습니다")


# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 분모가 없을 때 NULL을 유지하면서 관측값의 비율을 계산한다.
def fraction(numerator, denominator):
    if numerator is None or denominator is None or denominator == 0:
        return None
    return Decimal(numerator) / Decimal(denominator)


class Statistics:
    """호출자가 제공한 MySQL 연결에서 정보계만 읽는다."""

    def __init__(self, connection):
        self.connection = connection

    def _fetch(self, sql, params):
        with self.connection.cursor() as cursor:
            cursor.execute(sql, params)
            return list(cursor.fetchall())

    # 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 정보계 테이블의 마지막 적재 시각을 UTC 기준으로 반환한다.
    def data_as_of(self, *tables):
        allowed = {"analytics_payment", "analytics_settlement", "analytics_deposit"}
        if not tables or any(table not in allowed for table in tables):
            raise ValueError("지원하지 않는 정보계 테이블입니다")
        values = [self._fetch(
            f"SELECT MAX(loaded_at) AS loaded_at FROM bank_analytics_db.{table}", ()
        )[0]["loaded_at"] for table in tables]
        latest = max((value for value in values if value is not None), default=None)
        return latest.isoformat() + "Z" if latest is not None else None

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 허용된 정보계 차원과 기간만 매개변수화해 SQL 필터를 구성한다.
    def _where(self, period, alias, day_expression, *, merchant=True):
        clauses = [f"{day_expression} BETWEEN %s AND %s"]
        params = [period.start, period.end]
        for field in ("industry", "platform_id", "merchant_id"):
            value = getattr(period, field)
            if value is None:
                continue
            if field == "merchant_id" and not merchant:
                raise ValueError("입금 분석에는 입점사 필터를 적용할 수 없습니다")
            if field == "industry" and alias == "d":
                raise ValueError("입금 분석에는 산업 필터를 적용할 수 없습니다")
            clauses.append(f"{alias}.`{field}`=%s")
            params.append(value)
        return " AND ".join(clauses), params

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 허용된 일·주·월·분기 시작일 집계식만 선택한다.
    def _bucket(self, day_expression, grain):
        if grain not in GRAINS:
            raise ValueError(f"지원하지 않는 집계 단위: {grain}")
        return GRAINS[grain].format(day=day_expression)

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 승인일 기준 결제 건수·원승인액·평균 객단가와 승인 집단의 취소율을 계산한다.
    def payment_overview(self, period):
        where, params = self._where(period, "p", "p.payment_date")
        row = self._fetch(f"""
            SELECT COUNT(*) AS transaction_count,
                   SUM(p.payment_amount) AS approved_amount,
                   AVG(p.payment_amount) AS average_payment_amount,
                   SUM(CASE WHEN p.cancel_amount>0 THEN 1 ELSE 0 END) AS canceled_count,
                   SUM(p.cancel_amount) AS canceled_amount
            FROM bank_analytics_db.analytics_payment p WHERE {where}
        """, params)[0]
        row["cancel_count_rate"] = fraction(row["canceled_count"], row["transaction_count"])
        row["cancel_amount_rate"] = fraction(row["canceled_amount"], row["approved_amount"])
        return row

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 현재 기간과 동일한 길이의 직전 승인 집단을 비교해 결제금액 증감률을 계산한다.
    def payment_growth(self, period):
        days = (period.end - period.start).days + 1
        previous = Period(period.start - timedelta(days=days), period.start - timedelta(days=1),
                          period.industry, period.platform_id, period.merchant_id)
        current = self.payment_overview(period)
        prior = self.payment_overview(previous)
        growth = None
        if current["transaction_count"] and prior["transaction_count"]:
            growth = fraction(current["approved_amount"] - prior["approved_amount"],
                              prior["approved_amount"])
        return {"current": current, "previous": prior, "approved_amount_growth": growth,
                "previous_start": previous.start, "previous_end": previous.end}

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 승인 결제를 일·주·월·분기 시작일별로 묶어 거래량과 금액을 집계한다.
    def payment_series(self, period, grain="day"):
        bucket = self._bucket("p.payment_date", grain)
        where, params = self._where(period, "p", "p.payment_date")
        return self._fetch(f"""
            SELECT {bucket} AS period_start, COUNT(*) AS transaction_count,
                   SUM(p.payment_amount) AS approved_amount,
                   AVG(p.payment_amount) AS average_payment_amount
            FROM bank_analytics_db.analytics_payment p WHERE {where}
            GROUP BY period_start ORDER BY period_start
        """, params)

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 결제 승인일과 분리된 실제 취소 발생일의 취소 건수·금액을 집계한다.
    def cancellation_series(self, period, grain="day"):
        cancel_day = "DATE(DATE_ADD(p.canceled_at, INTERVAL 9 HOUR))"
        bucket = self._bucket(cancel_day, grain)
        where, params = self._where(period, "p", cancel_day)
        return self._fetch(f"""
            SELECT {bucket} AS period_start, COUNT(*) AS canceled_count,
                   SUM(p.cancel_amount) AS canceled_amount
            FROM bank_analytics_db.analytics_payment p
            WHERE {where} AND p.cancel_amount>0
            GROUP BY period_start ORDER BY period_start
        """, params)

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 허용된 산업·플랫폼·입점사·결제 속성·시간 차원을 조합해 결제 교차 분석을 수행한다.
    def cross_analysis(self, period, dimensions):
        dimensions = tuple(dimensions)
        if not dimensions or len(dimensions) > 4 or len(set(dimensions)) != len(dimensions):
            raise ValueError("교차 분석 차원은 서로 다른 1~4개여야 합니다")
        if any(name not in PAYMENT_DIMENSIONS for name in dimensions):
            raise ValueError("지원하지 않는 교차 분석 차원입니다")
        groups = [PAYMENT_DIMENSIONS[name] for name in dimensions]
        labels = ", ".join(f"{expr} AS `{name}`" for name, expr in zip(dimensions, groups))
        where, params = self._where(period, "p", "p.payment_date")
        return self._fetch(f"""
            SELECT {labels}, COUNT(*) AS transaction_count,
                   SUM(p.payment_amount) AS approved_amount,
                   AVG(p.payment_amount) AS average_payment_amount,
                   SUM(p.cancel_amount) AS cohort_canceled_amount,
                   SUM(p.card_amount_krw) AS known_card_amount
            FROM bank_analytics_db.analytics_payment p WHERE {where}
            GROUP BY {', '.join(groups)} ORDER BY {', '.join(groups)}
        """, params)

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 산업별 승인금액과 거래량을 선택한 기간 단위의 추이로 집계한다.
    def industry_trend(self, period, grain="month"):
        bucket = self._bucket("p.payment_date", grain)
        where, params = self._where(period, "p", "p.payment_date")
        return self._fetch(f"""
            SELECT {bucket} AS period_start, p.industry,
                   COUNT(*) AS transaction_count, SUM(p.payment_amount) AS approved_amount
            FROM bank_analytics_db.analytics_payment p WHERE {where}
            GROUP BY period_start,p.industry ORDER BY period_start,p.industry
        """, params)

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 플랫폼·입점사별 승인 실적을 검증된 입점사 귀속 범위에서 집계한다.
    def merchant_performance(self, period):
        where, params = self._where(period, "p", "p.payment_date")
        return self._fetch(f"""
            SELECT p.platform_id,p.merchant_id,COUNT(*) AS transaction_count,
                   SUM(p.payment_amount) AS approved_amount,
                   AVG(p.payment_amount) AS average_payment_amount
            FROM bank_analytics_db.analytics_payment p
            WHERE {where} AND p.merchant_id IS NOT NULL
            GROUP BY p.platform_id,p.merchant_id ORDER BY p.platform_id,p.merchant_id
        """, params)

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 플랫폼별 전체 승인 결제 건수·금액을 입점사 미확인 거래까지 포함해 집계한다.
    def platform_performance(self, period):
        return self.cross_analysis(period, ("platform_id",))

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 지급 예정·보류 스냅샷과 성공 이체 지급액을 서로 다른 기준 시각으로 집계한다.
    def settlement_summary(self, period):
        scheduled_day = "DATE(DATE_ADD(s.scheduled_at, INTERVAL 9 HOUR))"
        completed_day = "DATE(DATE_ADD(s.completed_at, INTERVAL 9 HOUR))"
        scheduled_where, scheduled_params = self._where(period, "s", scheduled_day)
        completed_where, completed_params = self._where(period, "s", completed_day)
        scheduled = self._fetch(f"""
            SELECT COUNT(*) AS scheduled_count,
                   SUM(s.scheduled_amount) AS scheduled_amount,
                   SUM(CASE WHEN s.recipient_type='PLATFORM'
                            THEN s.scheduled_amount ELSE 0 END)
                       AS platform_fee_scheduled_amount,
                   SUM(CASE WHEN s.payout_status='HELD' THEN 1 ELSE 0 END) AS held_count,
                   SUM(CASE WHEN s.payout_status='HELD' THEN s.scheduled_amount ELSE 0 END)
                       AS held_amount
            FROM bank_analytics_db.analytics_settlement s WHERE {scheduled_where}
        """, scheduled_params)[0]
        completed = self._fetch(f"""
            SELECT COUNT(*) AS paid_count, SUM(s.paid_amount) AS paid_amount,
                   SUM(CASE WHEN s.recipient_type='PLATFORM' THEN s.paid_amount ELSE 0 END)
                       AS platform_fee_paid_amount,
                   SUM(CASE WHEN s.recipient_type='MERCHANT' THEN s.paid_amount ELSE 0 END)
                       AS merchant_paid_amount
            FROM bank_analytics_db.analytics_settlement s
            WHERE {completed_where} AND s.transfer_status='SUCCEEDED'
        """, completed_params)[0]
        return {"scheduled": scheduled, "completed": completed}

    # 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 정산 예정일과 성공 지급일을 분리해 지정 단위별 집계를 반환한다.
    def settlement_series(self, period, grain="day", recipient_type=None):
        if recipient_type not in (None, "PLATFORM", "MERCHANT"):
            raise ValueError("지원하지 않는 정산 수취 유형입니다")
        scheduled_day = "DATE(DATE_ADD(s.scheduled_at, INTERVAL 9 HOUR))"
        completed_day = "DATE(DATE_ADD(s.completed_at, INTERVAL 9 HOUR))"
        scheduled_bucket = self._bucket(scheduled_day, grain)
        completed_bucket = self._bucket(completed_day, grain)
        scheduled_where, scheduled_params = self._where(period, "s", scheduled_day)
        completed_where, completed_params = self._where(period, "s", completed_day)
        if recipient_type:
            scheduled_where += " AND s.recipient_type=%s"
            completed_where += " AND s.recipient_type=%s"
            scheduled_params.append(recipient_type)
            completed_params.append(recipient_type)
        scheduled = self._fetch(f"""
            SELECT {scheduled_bucket} AS period_start,
                   COUNT(*) AS scheduled_count,
                   SUM(s.scheduled_amount) AS scheduled_amount,
                   SUM(CASE WHEN s.payout_status='HELD'
                            THEN s.scheduled_amount ELSE 0 END) AS held_amount
            FROM bank_analytics_db.analytics_settlement s
            WHERE {scheduled_where}
            GROUP BY period_start ORDER BY period_start
        """, scheduled_params)
        completed = self._fetch(f"""
            SELECT {completed_bucket} AS period_start,
                   COUNT(*) AS paid_count, SUM(s.paid_amount) AS paid_amount,
                   SUM(CASE WHEN s.recipient_type='PLATFORM'
                            THEN s.paid_amount ELSE 0 END) AS platform_fee_amount
            FROM bank_analytics_db.analytics_settlement s
            WHERE {completed_where} AND s.transfer_status='SUCCEEDED'
            GROUP BY period_start ORDER BY period_start
        """, completed_params)
        return {"scheduled": scheduled, "completed": completed}

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 성공 입금 집단의 원금과 현재 예약·지급·반환·가용 잔액을 구분해 집계한다.
    def deposit_summary(self, period):
        day = "DATE(DATE_ADD(d.deposited_at, INTERVAL 9 HOUR))"
        where, params = self._where(period, "d", day, merchant=False)
        return self._fetch(f"""
            SELECT COUNT(*) AS deposit_count, SUM(d.deposit_amount) AS deposited_amount,
                   SUM(d.reserved_amount) AS reserved_amount,
                   SUM(d.paid_amount) AS paid_amount,
                   SUM(d.returned_amount) AS returned_amount,
                   SUM(d.unsettled_amount) AS unsettled_amount,
                   SUM(d.available_amount) AS matched_available_amount,
                   SUM(CASE WHEN d.reconciliation_status='MATCHED' THEN 1 ELSE 0 END)
                       AS matched_count
            FROM bank_analytics_db.analytics_deposit d
            WHERE {where} AND d.deposit_status='SUCCEEDED'
        """, params)[0]

    # 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 성공한 PG 입금을 PG별로 묶어 실제 입금 및 현재 자금 상태를 집계한다.
    def deposit_by_pg(self, period, pg_id=None):
        if period.industry is not None or period.merchant_id is not None:
            raise ValueError("입금 분석에는 업종·입점사 필터를 적용할 수 없습니다")
        day = "DATE(DATE_ADD(d.deposited_at, INTERVAL 9 HOUR))"
        where, params = self._where(period, "d", day, merchant=False)
        if pg_id is not None:
            where += " AND d.pg_id=%s"
            params.append(pg_id)
        return self._fetch(f"""
            SELECT d.pg_id, SUM(d.deposit_amount) AS deposit_amount,
                   SUM(d.reserved_amount) AS reserved_amount,
                   SUM(d.paid_amount) AS paid_amount,
                   SUM(d.returned_amount) AS returned_amount,
                   SUM(d.unsettled_amount) AS unsettled_amount,
                   SUM(d.available_amount) AS available_amount
            FROM bank_analytics_db.analytics_deposit d
            WHERE {where} AND d.deposit_status='SUCCEEDED'
            GROUP BY d.pg_id ORDER BY d.pg_id
        """, params)

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 서울 기준 승인 요일과 시간별 결제 건수·금액을 집계한다.
    def payment_patterns(self, period):
        return {"weekday": self.cross_analysis(period, ("weekday",)),
                "hour": self.cross_analysis(period, ("hour",))}

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 발급사 확인 거래를 분모로 카드 결제 건수와 확인된 카드 승인액 비중을 계산한다.
    def issuer_share(self, period):
        where, params = self._where(period, "p", "p.payment_date")
        rows = self._fetch(f"""
            SELECT p.card_issuer AS issuer, COUNT(*) AS transaction_count,
                   SUM(p.card_amount_krw) AS card_amount
            FROM bank_analytics_db.analytics_payment p
            WHERE {where} AND p.card_issuer IS NOT NULL
            GROUP BY p.card_issuer ORDER BY p.card_issuer
        """, params)
        count = sum(row["transaction_count"] for row in rows)
        amounts = [row["card_amount"] for row in rows if row["card_amount"] is not None]
        amount_total = sum(amounts, Decimal(0)) if amounts else None
        for row in rows:
            row["count_share"] = fraction(row["transaction_count"], count)
            row["amount_share"] = fraction(row["card_amount"], amount_total)
        return {"known_issuer_count": count, "known_card_amount": amount_total,
                "issuers": rows}

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 산업 내 발급사 확인 거래를 분모로 우리카드 실적과 이용 비중을 산출한다.
    def woori_by_industry(self, period):
        where, params = self._where(period, "p", "p.payment_date")
        rows = self._fetch(f"""
            SELECT p.industry, COUNT(*) AS known_issuer_count,
                   SUM(CASE WHEN p.card_issuer='WOORI' THEN 1 ELSE 0 END) AS woori_count,
                   SUM(p.card_amount_krw) AS known_card_amount,
                   SUM(CASE WHEN p.card_issuer='WOORI' THEN p.card_amount_krw ELSE 0 END)
                       AS woori_card_amount
            FROM bank_analytics_db.analytics_payment p
            WHERE {where} AND p.card_issuer IS NOT NULL
            GROUP BY p.industry ORDER BY p.industry
        """, params)
        for row in rows:
            row["count_share"] = fraction(row["woori_count"], row["known_issuer_count"])
            row["amount_share"] = fraction(row["woori_card_amount"],
                                           row["known_card_amount"])
        return rows

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 전체와 산업별 우리카드 건수·카드 승인액·관측 거래 내 비중을 함께 반환한다.
    def woori_summary(self, period):
        issuers = self.issuer_share(period)
        woori = next((row for row in issuers["issuers"] if row["issuer"] == "WOORI"), None)
        overall = {
            "transaction_count": woori["transaction_count"] if woori else 0,
            "card_amount": woori["card_amount"] if woori else
            (Decimal(0) if issuers["known_card_amount"] is not None else None),
            "count_share": fraction(woori["transaction_count"] if woori else 0,
                                    issuers["known_issuer_count"]),
            "amount_share": fraction(woori["card_amount"] if woori else 0,
                                     issuers["known_card_amount"]),
            "known_issuer_count": issuers["known_issuer_count"],
            "known_card_amount": issuers["known_card_amount"],
        }
        return {"overall": overall, "by_industry": self.woori_by_industry(period)}

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 확인된 카드 유형 또는 소유자 유형별 건수·승인액 비중을 계산한다.
    def _card_attribute(self, period, column):
        if column not in ("card_type", "card_owner_type"):
            raise ValueError("지원하지 않는 카드 속성입니다")
        where, params = self._where(period, "p", "p.payment_date")
        rows = self._fetch(f"""
            SELECT p.`{column}` AS value, COUNT(*) AS transaction_count,
                   SUM(p.card_amount_krw) AS card_amount
            FROM bank_analytics_db.analytics_payment p
            WHERE {where} AND p.`{column}` IS NOT NULL
            GROUP BY p.`{column}` ORDER BY p.`{column}`
        """, params)
        total = sum(row["transaction_count"] for row in rows)
        amounts = [row["card_amount"] for row in rows if row["card_amount"] is not None]
        amount_total = sum(amounts, Decimal(0)) if amounts else None
        for row in rows:
            row["count_share"] = fraction(row["transaction_count"], total)
            row["amount_share"] = fraction(row["card_amount"], amount_total)
        return {"known_count": total, "known_card_amount": amount_total,
                "groups": rows}

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 카드 속성이 확인된 거래만으로 신용·체크와 개인·법인 비중을 비교한다.
    def card_comparison(self, period):
        return {"card_type": self._card_attribute(period, "card_type"),
                "card_owner_type": self._card_attribute(period, "card_owner_type")}

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 할부 개월 수와 할부 거래의 무이자 여부를 원천의 NULL·0·false와 구분해 집계한다.
    def installment_analysis(self, period):
        where, params = self._where(period, "p", "p.payment_date")
        terms = self._fetch(f"""
            SELECT CASE WHEN p.installment_months=0 THEN 'SINGLE' ELSE 'INSTALLMENT' END
                       AS installment_kind,
                   COUNT(*) AS transaction_count, SUM(p.card_amount_krw) AS card_amount
            FROM bank_analytics_db.analytics_payment p
            WHERE {where} AND p.installment_months IS NOT NULL
            GROUP BY installment_kind ORDER BY installment_kind
        """, params)
        interest = self._fetch(f"""
            SELECT p.is_interest_free, COUNT(*) AS transaction_count,
                   SUM(p.card_amount_krw) AS card_amount
            FROM bank_analytics_db.analytics_payment p
            WHERE {where} AND p.installment_months>0
            GROUP BY p.is_interest_free ORDER BY p.is_interest_free
        """, params)
        known = sum(row["transaction_count"] for row in interest
                    if row["is_interest_free"] is not None)
        for row in interest:
            row["count_share"] = fraction(row["transaction_count"], known) \
                if row["is_interest_free"] is not None else None
        return {"terms": terms, "interest_free": interest,
                "known_installment_count": sum(row["transaction_count"] for row in terms)}

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 간편결제 제공사별 거래를 미확인 제공사와 구분해 집계한다.
    def easy_pay_analysis(self, period):
        where, params = self._where(period, "p", "p.payment_date")
        rows = self._fetch(f"""
            SELECT p.easy_pay_provider AS provider,COUNT(*) AS transaction_count,
                   SUM(p.payment_amount) AS approved_amount,
                   SUM(p.easy_pay_amount_krw) AS known_easy_pay_amount
            FROM bank_analytics_db.analytics_payment p
            WHERE {where} AND p.payment_method='EASY_PAY'
            GROUP BY p.easy_pay_provider ORDER BY p.easy_pay_provider
        """, params)
        total = sum(row["transaction_count"] for row in rows)
        for row in rows:
            row["count_share"] = fraction(row["transaction_count"], total)
        return {"easy_pay_count": total, "providers": rows}

    # 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 결제별 환불 결과가 없어 환불률을 계산할 수 없음을 명시한다.
    def refund_rate(self, period):
        return {"rate": None,
                "reason": "정보계에 결제별 환불 완료 건수와 발생일이 없습니다"}
