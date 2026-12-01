# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 실제 정보계 이상징후 모델 학습·주입 평가·탐지·시각화를 수동 실행한다.
"""이상징후 수동 배치 명령 진입점."""

import json

from analytics.anomaly import train_all
from analytics.anomaly_visuals import render_all


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: DB 기반 모델과 발표 그래프를 만들고 민감정보 없이 건수를 출력한다.
def main():
    metadata, payments, _settlements, transaction, weekly, detected = train_all()
    plots = render_all(metadata, payments, transaction, weekly, detected)
    print(json.dumps({"model_version": metadata["model_version"],
                      "payments": metadata["payment_rows"],
                      "weekly_rows": metadata["weekly_rows"],
                      "detections": len(detected), "plots": len(plots),
                      "families": {name: report["status"] for name, report in
                                   metadata["families"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
