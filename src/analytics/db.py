# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 은행 내부 MySQL 연결을 생성하고 분석 요청의 남은 시간에 맞춰 입출력을 제한한다.
"""은행 내부 스키마를 사용하는 MySQL 연결 설정."""

import os
from contextvars import ContextVar
from time import perf_counter


analysis_deadline: ContextVar[float | None] = ContextVar("analysis_deadline", default=None)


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


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 요청 제한 시간이 지정됐으면 연결·읽기·쓰기 제한에 적용한다.
def connect():
    import pymysql

    options = connection_settings()
    deadline = analysis_deadline.get()
    if deadline is not None:
        remaining = deadline - perf_counter()
        if remaining <= 0:
            raise TimeoutError("금융 분석의 조회 시간이 초과됐습니다.")
        options.update(connect_timeout=remaining, read_timeout=remaining, write_timeout=remaining)
    return pymysql.connect(**options, cursorclass=pymysql.cursors.DictCursor)
