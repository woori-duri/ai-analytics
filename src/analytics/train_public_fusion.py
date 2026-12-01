# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 공식 공공데이터를 캐시·결합하고 A/B/C 모델 실험과 발표용 그래프를 재실행한다.
"""기존 내부 모델을 보존하는 공공데이터 추가 실험 진입점."""

import json

from analytics.forecast_visuals import draw_public_fusion
from analytics.public_fusion import train_fusion


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 실제 수집·평가 결과와 생성 그래프 건수만 비밀값 없이 출력한다.
def main():
    manifest, frame, joined, metrics, backtests = train_fusion()
    plots = draw_public_fusion(frame, joined, metrics, backtests, manifest["selection"])
    print(json.dumps({"payments": manifest["payments"],
                      "holidays": manifest["holiday_count"],
                      "asos_rows": manifest["asos_station_rows"],
                      "feature_rows": manifest["feature_rows"],
                      "comparisons": len(metrics), "plots": len(plots),
                      "selected": {name: value["variant"]
                                   for name, value in manifest["selection"].items()}},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
