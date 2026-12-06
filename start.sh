#!/usr/bin/env bash
# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 준비된 Python 3.12 환경과 설정을 사용해 분석 서버를 실행한다.
set +x
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./setup.sh
if ! find_analytics_python; then
    printf '%s\n' "Python 3.12 가상환경이 없습니다. bash setup.sh를 먼저 실행하세요." >&2
    exit 1
fi
analytics_environment start
