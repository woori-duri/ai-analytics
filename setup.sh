#!/usr/bin/env bash
# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 기존 Python 3.12 환경에서 정보계와 금융 AI 분석 서버를 시작할 설정 및 패키지를 확인한다.

# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: Git Bash와 macOS에서 기존 Python 3.12 가상환경 실행 파일을 찾는다.
find_analytics_python() {
    local candidate
    for candidate in .venv312/bin/python .venv312/Scripts/python.exe .venv/bin/python .venv/Scripts/python.exe; do
        if [ -f "$candidate" ] && "$candidate" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix)' >/dev/null 2>&1; then
            analytics_python=$candidate
            return 0
        fi
    done
    return 1
}

# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 필요한 패키지와 이 레포의 editable 설치가 이미 준비되었는지 확인한다.
analytics_packages_ready() {
    "$analytics_python" - <<'PY' >/dev/null 2>&1 && "$analytics_python" -m pip check >/dev/null 2>&1
from importlib.metadata import distribution, version
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit
from urllib.request import url2pathname

for raw in Path("requirements.txt").read_text(encoding="utf-8").splitlines():
    requirement = raw.split("#", 1)[0].strip()
    if not requirement:
        continue
    spec = re.fullmatch(r"([A-Za-z0-9_.-]+)(?:\[[A-Za-z0-9_,.-]+\])?(?:==([A-Za-z0-9_.+-]+))?", requirement)
    if not spec:
        sys.exit(1)
    installed = version(spec[1])
    if spec[2] is not None and installed != spec[2]:
        sys.exit(1)
project = distribution("wooriduri-ai-analytics")
installation = json.loads(project.read_text("direct_url.json") or "{}")
url = urlsplit(installation.get("url", ""))
if (
    not installation.get("dir_info", {}).get("editable") or url.scheme != "file"
    or Path(url2pathname(url.path)).resolve() != Path.cwd()
):
    sys.exit(1)
PY
}


# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 설정의 비밀값을 보존하고 금융 AI와 분석 서비스 실행에 필요한 패키지를 확인한다.
analytics_environment() {
    "$analytics_python" - "$1" <<'PY'
from importlib.util import find_spec
from io import StringIO
import os
from pathlib import Path
import re
from secrets import token_hex
import sys
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

try:
    from dotenv.parser import parse_stream
except ImportError:
    sys.exit("필수 패키지가 없습니다. bash setup.sh를 실행하세요.")

MODE = sys.argv[1]
LOCAL_ENV = Path(".env")
BACKEND_ENV = Path("../backend/.env")
KEY = "ANALYTICS_INTERNAL_KEY"
DB_KEYS = ("DB_HOST", "DB_PORT", "DB_USER", "DB_PASSWORD")
PLACEHOLDERS = {"", "replace_with_local_secret", "replace_with_local_internal_key"}
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def read_env(path):
    if not path.exists():
        return "", {}
    content = path.read_bytes().decode("utf-8-sig")
    bindings = list(parse_stream(StringIO(content)))
    if any(binding.error for binding in bindings):
        raise ValueError("invalid dotenv")
    return content, {binding.key: binding.value for binding in bindings if binding.key is not None}


def present(value):
    return value is not None and value.strip() not in PLACEHOLDERS


def dotenv_value(value):
    escaped = value.replace("\\", "\\\\").replace("'", "\\'")
    return "'" + escaped + "'"


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 기존 줄과 설정을 보존하고 누락된 값만 별도 임시 파일을 통해 저장한다.
def write_env(path, content, changes, *, shell_compatible=False):
    if path.is_symlink():
        raise ValueError("symbolic link")
    bindings = list(parse_stream(StringIO(content)))
    last = {binding.key: i for i, binding in enumerate(bindings) if binding.key is not None}
    ending = "\r\n" if "\r\n" in content else "\n"
    lines = [binding.original.string for binding in bindings]
    for name, value in changes.items():
        if shell_compatible:
            if not re.fullmatch(r"[A-Za-z0-9_+./=:-]+", value):
                raise ValueError("unsupported Spring shared key")
            encoded = value
        else:
            encoded = dotenv_value(value)
        line = f"{name}={encoded}{ending}"
        if name in last:
            lines[last[name]] = line
        else:
            if lines and not lines[-1].endswith(("\r", "\n")):
                lines.append(ending)
            lines.append(line)
    temp = None
    try:
        with NamedTemporaryFile(mode="wb", dir=path.parent, prefix=".env.tmp.", delete=False) as handle:
            temp = Path(handle.name)
            handle.write("".join(lines).encode("utf-8"))
        os.replace(temp, path)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 로컬 Mock 은행 DB가 확인되고 기존 설정과 충돌하지 않을 때만 접속 정보를 복사한다.
def copy_local_db(local, backend):
    raw_url = backend.get("BANK_DATASOURCE_URL") or ""
    url = urlsplit(raw_url.removeprefix("jdbc:"))
    if (
        not raw_url.startswith("jdbc:mysql://")
        or url.hostname not in LOCAL_HOSTS
        or url.port != 3307
        or not Path("../backend/mysql/docker-compose.yml").is_file()
    ):
        return {}
    old_example = (
        not any(name in os.environ for name in DB_KEYS)
        and local.get("DB_HOST") == "127.0.0.1" and local.get("DB_PORT") == "3306"
        and local.get("DB_USER") == "analytics_user" and local.get("DB_PASSWORD") == "replace_with_local_secret"
    )
    configured = {name: os.environ.get(name, local.get(name)) for name in DB_KEYS}
    host, port = configured["DB_HOST"], configured["DB_PORT"]
    if not old_example and (
        (present(host) and host not in LOCAL_HOSTS) or (present(port) and port != "3307")
    ):
        return {}
    updates = {}
    for name, value in (("DB_HOST", url.hostname), ("DB_PORT", str(url.port))):
        if name not in os.environ and (old_example or not present(local.get(name))):
            updates[name] = value
    user, password = backend.get("BANK_DATASOURCE_USERNAME"), backend.get("BANK_MYSQL_ROOT_PASSWORD")
    current_user, current_password = configured["DB_USER"], configured["DB_PASSWORD"]
    compatible = (
        (old_example and "DB_USER" not in os.environ)
        or not present(current_user) or current_user == user
    ) and (not present(current_password) or current_password == password)
    if compatible and present(user) and present(password) and not any(x in password for x in ("\n", "\r")):
        if "DB_USER" not in os.environ and (old_example or not present(local.get("DB_USER"))):
            updates["DB_USER"] = user
        if "DB_PASSWORD" not in os.environ and not present(local.get("DB_PASSWORD")):
            updates["DB_PASSWORD"] = password
    return updates


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 양쪽 공유 키를 비교하고 실제 설정의 누락과 잘못된 포트를 안내한다.
def environment():
    local_text, local = read_env(LOCAL_ENV)
    backend_text, backend = read_env(BACKEND_ENV)
    backend_value = backend.get(KEY)
    local_value = local.get(KEY)
    conflicting = present(local_value) and present(backend_value) and local_value != backend_value
    if MODE == "setup":
        created = not LOCAL_ENV.exists()
        if created:
            local_text, local = read_env(Path(".env.example"))
            local_value = local.get(KEY)
        updates = copy_local_db(local, backend) if BACKEND_ENV.exists() else {}
        if not BACKEND_ENV.exists():
            print("backend/.env가 없습니다. Spring 설정을 준비한 뒤 bash setup.sh를 다시 실행하세요.")
        elif not conflicting:
            shared = next((value for value in (local_value, backend_value) if present(value)), None)
            shared = shared or token_hex(32)
            if not present(backend_value):
                if re.fullmatch(r"[A-Za-z0-9_+./=:-]+", shared):
                    write_env(BACKEND_ENV, backend_text, {KEY: shared}, shell_compatible=True)
                    backend_value = shared
                    print("Spring 공유 키를 설정했습니다. 실행 중인 Spring은 재시작하세요.")
                else:
                    print("기존 공유 키를 Spring 환경 파일에 자동 복사할 수 없습니다. 양쪽 키를 수동으로 맞춰 주세요.")
            if not present(local_value) and present(backend_value):
                updates[KEY] = backend_value
        if created or updates:
            write_env(LOCAL_ENV, local_text, updates)
            _, local = read_env(LOCAL_ENV)
            if "DB_PASSWORD" in updates:
                print("로컬 Mock 은행 DB의 누락된 접속 설정을 가져왔습니다.")

    config = {name: os.environ.get(name, local.get(name)) for name in (*DB_KEYS, KEY)}
    missing = [name for name, value in config.items() if name != "DB_PORT" and not present(value)]
    if missing:
        print("설정 필요: " + ", ".join(missing))
    port = config["DB_PORT"] or "3306"
    invalid_port = not (port.isascii() and port.isdecimal() and len(port) <= 5 and 1 <= int(port) <= 65535)
    if invalid_port:
        print("DB_PORT는 1~65535 사이의 포트 번호여야 합니다.")
    effective_key = config[KEY]
    mismatch = conflicting or (present(backend_value) and present(effective_key) and backend_value != effective_key)
    if mismatch:
        print("Spring과 FastAPI의 공유 키가 다릅니다. 두 파일과 실행 환경을 확인하세요.")
    backend_key_missing = BACKEND_ENV.exists() and not present(backend_value)
    if backend_key_missing:
        print("backend/.env에 ANALYTICS_INTERNAL_KEY 설정이 필요합니다.")

    if MODE == "setup":
        for name in (
            "forecast/global/forecast_models.joblib",
            "anomaly/global/anomaly_models.joblib",
            "merchant_clustering/global/merchant_clustering.joblib",
            "payment_clustering/global/payment_clustering.joblib",
        ):
            model = Path("artifacts") / name
            if not model.is_file() or model.stat().st_size == 0:
                print(f"모델 준비 필요: {model}")

    if missing or invalid_port or mismatch or backend_key_missing:
        sys.exit("환경 설정을 확인한 뒤 bash setup.sh를 실행하세요.")
    if MODE == "setup":
        print("환경 설정 완료. bash start.sh로 실행하세요.")
        return

    # dotenv의 변수 치환으로 실제 비밀번호가 바뀌지 않도록 인증 설정을 먼저 전달한다.
    os.environ.update({name: value for name, value in config.items() if value is not None})
    os.environ["DB_PORT"] = port
    if any(find_spec(name) is None for name in ("fastapi", "uvicorn", "pymysql", "pandas", "sklearn", "holidays", "cryptography", "langchain_core", "langgraph")):
        sys.exit("필수 패키지가 없습니다. bash setup.sh를 실행하세요.")
    import uvicorn

    print("분석 서버를 시작합니다. (PORT: 8000)", flush=True)
    uvicorn.run("analytics.api.main:app", app_dir="src", host="127.0.0.1", port=8000)


try:
    environment()
except (OSError, UnicodeError, ValueError):
    sys.exit("환경 파일을 읽거나 저장하지 못했습니다. 파일 형식과 쓰기 권한을 확인해 주세요.")
PY
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    set +x
    set -e
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
    for repo in . ../backend; do
        if command -v git >/dev/null 2>&1 && git -C "$repo" ls-files --error-unmatch .env >/dev/null 2>&1; then
            printf '%s\n' "Git이 추적하는 .env에는 자동으로 비밀값을 쓰지 않습니다." >&2
            exit 1
        fi
    done
    if ! find_analytics_python; then
        if [ -e .venv312 ]; then
            printf '%s\n' "기존 .venv312에서 Python 3.12를 실행할 수 없습니다. 경로를 확인하거나 다른 이름으로 옮긴 뒤 다시 실행하세요." >&2
            exit 1
        fi
        bootstrap=()
        if command -v py >/dev/null 2>&1 && py -3.12 -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' >/dev/null 2>&1; then
            bootstrap=(py -3.12)
        else
            for candidate in python3.12 python3 python; do
                if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' >/dev/null 2>&1; then
                    bootstrap=("$candidate")
                    break
                fi
            done
        fi
        if [ "${#bootstrap[@]}" -eq 0 ]; then
            printf '%s\n' "Python 3.12를 설치하고 새 터미널에서 bash setup.sh를 실행하세요." >&2
            exit 1
        fi
        if ! "${bootstrap[@]}" -m venv .venv312 >/dev/null 2>&1 || ! find_analytics_python; then
            printf '%s\n' "Python 3.12 가상환경 생성에 실패했습니다." >&2
            exit 1
        fi
    fi

    if analytics_packages_ready; then
        printf '%s\n' "설치된 분석 서비스 패키지와 프로젝트를 재사용합니다."
    else
        printf '%s\n' "분석 서비스 패키지와 프로젝트를 설치합니다."
        if ! "$analytics_python" -m pip --disable-pip-version-check install -r requirements.txt -e . >/dev/null 2>&1; then
            printf '%s\n' "패키지 설치에 실패했습니다. Python 패키지 인덱스 접속과 가상환경 쓰기 권한을 확인하세요." >&2
            exit 1
        fi
    fi
    analytics_environment setup
fi
