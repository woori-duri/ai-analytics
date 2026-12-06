"""합성 CSV 로딩과 정보계 분석 규격 변환."""

from pathlib import Path

import pandas as pd

from .transaction_preprocessing import COMMON_COLUMNS


CSV_COLUMN_MAPPING = {
    "platform_key": "platform_id",
    "merchant_key": "merchant_id",
    "amount_krw": "payment_amount",
    "cancel_amount_krw": "cancel_amount"
}


DATASET_FILES = {
    "normal": "normal_transactions.csv",
    "anomaly": "anomaly_transactions.csv",
    "weather": "weather_transactions.csv"
}


def load_transactions(dataset="normal", data_dir=None):

    if data_dir is None:
        raise ValueError("data_dir에 CSV 데이터 폴더를 지정해 주세요.")

    if dataset not in DATASET_FILES:
        raise ValueError(f"지원하지 않는 데이터셋: {dataset}")

    filename = DATASET_FILES[dataset]
    path = Path(data_dir) / filename

    if not path.exists():
        raise FileNotFoundError(path)

    frame = pd.read_csv(
        path,
        encoding="utf-8-sig",
        low_memory=False
    )

    return frame


def adapt_csv_transactions(frame):

    result = frame.rename(columns=CSV_COLUMN_MAPPING)

    missing_columns = set(COMMON_COLUMNS) - set(result.columns)

    if missing_columns:
        raise ValueError(f"누락 컬럼: {missing_columns}")

    result = result[COMMON_COLUMNS].copy()

    # 카드 기반 간편결제 중 카드 전액 승인 거래
    card_easy_pay = (
        result["payment_method"].eq("EASY_PAY")
        & result["easy_pay_funding_type"].eq("CARD")
        & result["card_amount_krw"].eq(result["payment_amount"])
    ).fillna(False)

    # 합성 데이터의 간편결제 금액을 실제 DB 의미에 맞게 변환
    # 카드로 전액 결제했으므로 현금성 결제금액은 0원
    result.loc[
        card_easy_pay, "easy_pay_amount_krw"
    ] = 0

    return result
