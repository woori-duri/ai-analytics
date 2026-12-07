# 담당자: 김다윤 | 날짜: 2026-12-07 | 기능: Jenkins의 로컬 은행 DB 인증정보를 읽고 임시 테이블 통합 테스트를 실행합니다.
"""운영 RDS 주소를 거부하고 기존 Docker bank-db에서만 검증한다."""

import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit

from dotenv import dotenv_values


# 담당자: 김다윤 | 날짜: 2026-12-07 | 기능: 로컬 은행 JDBC 주소를 검증하고 비밀값을 출력하지 않은 채 테스트 환경으로 변환합니다.
def test_environment():
    config = dotenv_values(os.environ["DB_ENV_FILE"], interpolate=False)
    required = (
        "BANK_DATASOURCE_URL",
        "BANK_DATASOURCE_USERNAME",
        "BANK_MYSQL_ROOT_PASSWORD",
    )
    if any(not config.get(name) for name in required):
        raise ValueError("로컬 DB 인증파일의 은행 연결 항목이 누락됐습니다.")
    url = config["BANK_DATASOURCE_URL"]
    if not url.startswith("jdbc:mysql://"):
        raise ValueError("은행 DB 주소는 로컬 MySQL JDBC 형식이어야 합니다.")
    parsed = urlsplit(url.removeprefix("jdbc:"))
    if (parsed.hostname, parsed.port) not in {
        ("localhost", 3307),
        ("127.0.0.1", 3307),
        ("bank-db", 3306),
    }:
        raise ValueError("로컬 bank-db 주소만 허용합니다. RDS나 다른 DB로 실행하지 않습니다.")
    env = os.environ.copy()
    env.update(
        DB_HOST="bank-db",
        DB_PORT="3306",
        DB_USER=config["BANK_DATASOURCE_USERNAME"],
        DB_PASSWORD=config["BANK_MYSQL_ROOT_PASSWORD"],
        ETL_MYSQL_INTEGRATION="1",
        PYTHON_DOTENV_DISABLED="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
    )
    return env


# 담당자: 김다윤 | 날짜: 2026-12-07 | 기능: 기존 MySQL 통합 테스트만 활성화하고 실패를 Jenkins 빌드 실패로 전달합니다.
def main():
    try:
        env = test_environment()
    except (KeyError, ValueError, OSError):
        print("로컬 DB 설정 확인 실패: Secret file의 은행 항목과 로컬 JDBC 주소를 확인하세요.", file=sys.stderr)
        return 1
    root = Path(__file__).resolve().parents[1]
    return subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_mysql_etl.py", "-v"],
        cwd=root,
        env=env,
        check=False,
    ).returncode


if __name__ == "__main__":
    sys.exit(main())
