# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 군집 배치 경로를 구성하고 저장 결과 및 버전이 검증된 모델을 조회한다.
"""군집 산출물 위치와 읽기 전용 조회."""

import json
import os
from importlib.metadata import version
from pathlib import Path
from uuid import UUID

import joblib
from dotenv import load_dotenv

from analytics.forecast import ARTIFACTS


SCHEMA_VERSION = 1
FAMILIES = ("merchant", "payment")
MODEL_PACKAGES = ("scikit-learn", "numpy", "scipy", "pandas", "joblib")


class ClusteringArtifactError(RuntimeError):
    """저장 결과 또는 모델을 사용할 수 없을 때 발생하는 오류."""


def output_directory():
    load_dotenv()
    return Path(os.environ.get("CLUSTERING_ARTIFACTS_DIR") or ARTIFACTS / "clustering")


def model_versions():
    return {package: version(package) for package in MODEL_PACKAGES}


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 현재 배치의 식별자와 결과 형식을 검증하고 지정된 분석의 저장 리포트를 읽는다.
def read_report(family, root=None):
    if family not in FAMILIES:
        raise ValueError("군집 분석 종류는 merchant 또는 payment여야 합니다.")
    root = output_directory() if root is None else Path(root)
    try:
        pointer = json.loads((root / "latest.json").read_text(encoding="utf-8"))
        run_id = pointer["run_id"]
        if not isinstance(run_id, str):
            raise ValueError("배치 식별자가 문자열이 아님")
        run_id = str(UUID(run_id))
        directory = root / "runs" / run_id / family
        report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        if (report["schema_version"] != SCHEMA_VERSION or report["run_id"] != run_id
                or report["family"] != family):
            raise ValueError("저장 포맷 불일치")
    except FileNotFoundError as exc:
        raise ClusteringArtifactError("저장된 군집 결과가 없습니다. 배치 학습을 실행하세요.") from exc
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ClusteringArtifactError("군집 결과가 손상되었거나 지원하지 않는 형식입니다.") from exc
    return directory, report


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 신뢰하는 로컬 산출물의 라이브러리 버전을 역직렬화 전에 확인한다.
def load_model(family, root=None):
    directory, report = read_report(family, root)
    model_file = directory / "model.joblib"
    if not model_file.is_file():
        raise ClusteringArtifactError("저장된 군집 모델이 없습니다. 배치 학습을 실행하세요.")
    if report.get("model_versions") != model_versions():
        raise ClusteringArtifactError("군집 모델의 라이브러리 버전이 다릅니다. 현재 환경에서 재학습하세요.")
    try:
        return joblib.load(model_file)
    except Exception as exc:
        raise ClusteringArtifactError("저장된 군집 모델을 읽을 수 없습니다. 배치 학습을 실행하세요.") from exc
