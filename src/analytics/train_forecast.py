# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 정보계 예측 모델 학습과 평가·시각화를 수동 명령으로 재실행한다.
"""수동 배치 학습 진입점."""

import json

from analytics.forecast import ARTIFACTS, train_all
from analytics.forecast_visuals import render_all


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 실제 데이터 학습과 300 DPI 발표용 그래프를 한 번에 생성한다.
def main():
    metadata, eda, frame = train_all()
    plots = render_all(frame, metadata, eda)
    ready = sum(
        selected.get("status") == "READY"
        for unit in metadata["units"].values()
        for report in unit["metrics"].values()
        for selected in report.get("selected", {}).values()
    )
    print(json.dumps({"model_version": metadata["model_version"],
                      "raw_rows": eda["raw_rows"], "units": len(metadata["units"]),
                      "ready_models": ready, "plots": len(plots),
                      "artifacts": str(ARTIFACTS)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
