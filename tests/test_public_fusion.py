# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 공공데이터 키의 단일 디코딩과 외부 특성의 미래 관측 누수 방지를 검증한다.
"""네트워크 없이 공공데이터 결합 경계를 확인한다."""

from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from analytics.public_data import service_key
from analytics.public_fusion import fused_feature


class PublicFusionTests(TestCase):
    # 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 환경변수의 퍼센트 인코딩을 정확히 한 번만 해제한다.
    def test_service_key_unquotes_once(self):
        with patch("analytics.public_data.os.getenv", return_value="a%252Bb"):
            self.assertEqual(service_key(), "a%2Bb")

    # 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 기준일 뒤 관측값 변경이 다단계 기상 특성에 영향을 주지 않는다.
    def test_weather_after_origin_is_not_used(self):
        dates = pd.date_range("2026-01-01", periods=20)
        history = pd.DataFrame({"gross_sales": [100.0] * 20,
                                "transaction_count": [2.0] * 20}, index=dates)
        holidays = pd.DataFrame({"is_holiday": [0] * 20,
                                 "is_substitute_holiday": [0] * 20}, index=dates)
        weather = pd.DataFrame({"mean_temperature": list(range(20)),
                                "mean_precipitation": [0.0] * 20,
                                "rain_station_ratio": [0.0] * 20}, index=dates)
        changed = weather.copy()
        changed.loc["2026-01-10":, "mean_temperature"] = 999.0
        origin = pd.Timestamp("2026-01-10")
        one = fused_feature(pd.Timestamp("2026-01-12"), history, holidays,
                            weather, "C", origin)
        two = fused_feature(pd.Timestamp("2026-01-12"), history, holidays,
                            changed, "C", origin)
        self.assertEqual(one, two)
