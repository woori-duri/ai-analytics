# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 환경변수로 은행 내부 MySQL 서버 연결을 생성한다.
"""은행 내부 스키마를 사용하는 MySQL 연결 설정."""

import os


# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 로컬 설정 파일과 환경변수에서 MySQL 접속값을 읽는다.
def connection_settings():
    from dotenv import load_dotenv

    load_dotenv()
    required = ("DB_HOST", "DB_USER", "DB_PASSWORD")
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise ValueError(f"필수 DB 환경변수 누락: {', '.join(missing)}")
    return {
        "host": os.environ["DB_HOST"],
        "port": int(os.getenv("DB_PORT", "3306")),
        "user": os.environ["DB_USER"],
        "password": os.environ["DB_PASSWORD"],
        "charset": "utf8mb4",
        "autocommit": False,
    }


# 담당자: 최윤하 | 날짜: 2026-11-30 | 기능: 사전 검증된 환경변수로 사전 형태 결과를 반환하는 MySQL 연결을 연다.
def connect():
    import pymysql

    return pymysql.connect(
        **connection_settings(), cursorclass=pymysql.cursors.DictCursor
    )
