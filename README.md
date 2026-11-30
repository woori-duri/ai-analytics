# ai-analytics

은행 내부 데이터 기반 정보계 ETL입니다. 운영 경로는 `bank_interface_db`,
`bank_settlement_db`, `bank_core_db`만 읽고 `bank_analytics_db`에 적재합니다.
PG·플랫폼 원천 DB는 직접 조회하지 않습니다.

## 설치와 실행

Python 3.12 가상환경을 만든 뒤 Windows와 macOS에서 공통으로 실행합니다.

```sh
python -m pip install -e .
```

`.env.example`을 참고해 `.env` 또는 환경변수에 접속값을 지정합니다.
`DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`를 사용하며, 모든 은행 스키마는
같은 MySQL 서버에 있어야 합니다. 서버가 Docker로 이동하면 접속값만 변경합니다.
계정에는 내부 스키마 SELECT와 정보계 네 테이블의 INSERT·UPDATE 권한이 필요합니다.

```sh
python -m analytics.etl
python -m unittest discover -s tests -v
```

ETL은 결제·주문의 매칭 및 금액, 지급·이체 금액, 입금 잔액을 검증한 뒤
한 트랜잭션에서 결제, 정산, 입금, 입점사 일별 행을 UPSERT합니다.
누락·중복·불일치가 있으면 롤백합니다. 일별 집계는 서울 기준 승인일에 결제,
취소일에 취소, 성공 이체 완료일에 지급을 기록합니다. 아직 매칭된 결제가 없는 입금은
입금 테이블에만 반영됩니다. 원천이 비어 있으면 적재 행도 0건입니다.
주문이 아직 매칭되지 않은 결제는 입점사와 주문 revision을 NULL로 적재하고,
입점사 일별 집계에서는 매칭 전까지 제외합니다.
주문·PG 값이 불일치하면 결제 원천은 보존하되 입점사 귀속을 제외하고
`source_lineage.order_match_status`에 `MISMATCHED`를 기록합니다.
과거 시점의 미지급 잔액은 사건 이력 복원이 필요하므로 현재 NULL로 둡니다.

`tests/test_etl.py`는 실제 DB를 변경하지 않는 합성 은행 내부 데이터 테스트입니다.
대외계 구현 전에도 검증할 수 있습니다. `data/sql/01_schema.sql`은 최신 정보계
스키마의 참고 DDL이며 실행 시 자동 적용하지 않습니다.

실제 MySQL의 UPSERT·재실행·롤백은 세션 임시 테이블을 만드는 선택 실행 테스트로
검증합니다. 레포 루트의 Git Bash에서는 다음 명령을 실행합니다.

```sh
ETL_MYSQL_INTEGRATION=1 python -m unittest discover -s tests -v
```

PowerShell에서는 `$env:ETL_MYSQL_INTEGRATION='1'`을 설정한 뒤 같은
`python -m unittest discover -s tests -v`를 실행합니다. 이 테스트는 정보계
운영 테이블에 행을 넣지 않습니다.

설계 결정과 후속 단계는 `PROJECT_CONTEXT.md`와 `DEVELOPMENT_PLAN.md`에 기록합니다.

## 기본 통계 및 교차 분석

`src/analytics/statistics.py`의 `Statistics`는 정보계 MySQL 연결을 받아
결제·정산·입금·카드·간편결제 지표를 조회합니다. SQL에서 그룹별 집계를
수행하고 동일 길이 기간 비교만 Python에서 계산합니다. 지표 정의와
현재 계산할 수 없는 환불률의 이유는 `STATISTICS_METRICS.md`를 참고합니다.
API 응답 형식은 아직 정하지 않았습니다.

레포 루트의 Git Bash에서 통계용 MySQL 세션 임시 테이블 테스트를 실행할 때는
다음 명령을 사용합니다. 운영 정보계 테이블에는 데이터를 적재하지 않습니다.

```sh
STATISTICS_MYSQL_INTEGRATION=1 python -m unittest discover -s tests -v
```

PowerShell에서는 `$env:STATISTICS_MYSQL_INTEGRATION='1'`을 설정한 뒤 같은
`python -m unittest discover -s tests -v`를 실행합니다.
