# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 공식 공공데이터를 안전하게 조회하고 로컬 캐시에 보존해 결제 데이터와 결합한다.
"""공식 공공데이터 수집 인터페이스; 학습 데이터가 없으면 호출하지 않는다."""

import json
import os
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree

import pandas as pd
import requests
from dotenv import load_dotenv


HOLIDAY_URL = "https://apis.data.go.kr/B090041/openapi/service/SpcdeInfoService/getRestDeInfo"
WEATHER_URL = "https://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getVilageFcst"
ASOS_URL = "https://apis.data.go.kr/1360000/AsosDalyInfoService/getWthrDataList"
MIDDLE_URL = "https://apis.data.go.kr/1360000/MidFcstInfoService/getMidTa"
CACHE = Path(__file__).resolve().parents[2] / "artifacts" / "public_data"
STATIONS = {"108": "서울", "105": "강릉", "133": "대전", "143": "대구",
            "156": "광주", "159": "부산", "184": "제주"}


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 환경변수 인증키를 노출하지 않고 정확히 한 번 URL 디코딩한다.
def service_key():
    load_dotenv()
    value = os.getenv("DATA_GO_KR_SERVICE_KEY")
    if not value or value.startswith("example-"):
        raise ValueError("공공데이터 인증키가 설정되지 않았습니다")
    return unquote(value)


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 키와 요청 URL을 노출하지 않고 HTTPS 공공 API의 서비스 코드를 검증한다.
def request_public(url, params, xml=False):
    try:
        response = requests.get(url, params=params, timeout=(5, 20))
        response.raise_for_status()
        if xml:
            root = ElementTree.fromstring(response.content)
            if root.findtext(".//resultCode") != "00":
                raise ValueError("서비스 오류")
            return root
        payload = response.json()["response"]
        if payload["header"]["resultCode"] != "00":
            raise ValueError("서비스 오류")
        return payload["body"]
    except (requests.RequestException, ValueError, KeyError, ElementTree.ParseError):
        raise RuntimeError("공공데이터 API 응답을 확인할 수 없습니다") from None


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 천문연구원 공휴일 API를 월별로 조회해 확인된 휴일 날짜만 반환한다.
def official_holidays(year, month, key=None):
    root = request_public(HOLIDAY_URL,
                          {"ServiceKey": key or service_key(), "solYear": year,
                           "solMonth": f"{month:02d}", "pageNo": 1, "numOfRows": 100}, xml=True)
    return {date.fromisoformat(f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}")
            for item in root.findall(".//item")
            if item.findtext("isHoliday") == "Y"
            for raw in [item.findtext("locdate")] if raw}


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 확정된 격자 좌표의 기상청 단기예보 기온·강수 항목만 조회한다.
def official_short_forecast(base_date, base_time, nx, ny, key=None):
    if nx is None or ny is None:
        raise ValueError("검증된 기상 격자 좌표가 필요합니다")
    body = request_public(WEATHER_URL,
                          {"serviceKey": key or service_key(), "pageNo": 1,
                           "numOfRows": 1000, "dataType": "JSON",
                           "base_date": base_date.strftime("%Y%m%d"),
                           "base_time": base_time, "nx": nx, "ny": ny})
    return [item for item in body.get("items", {}).get("item", [])
            if item.get("category") in ("TMP", "PCP")]


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: ASOS 관측소별 실제 일자료를 조회하고 날짜·기온·강수량만 추출한다.
def official_asos(start, end, station, key=None):
    body = request_public(ASOS_URL,
                          {"serviceKey": key or service_key(), "pageNo": 1,
                           "numOfRows": 999, "dataType": "JSON", "dataCd": "ASOS",
                           "dateCd": "DAY", "startDt": start.strftime("%Y%m%d"),
                           "endDt": end.strftime("%Y%m%d"), "stnIds": station})
    items = body.get("items", {}).get("item", [])
    if int(body.get("totalCount", 0)) > len(items):
        raise RuntimeError("ASOS 응답이 한 페이지에 모두 포함되지 않았습니다")
    return [{"date": item["tm"], "station_id": str(item["stnId"]),
             "temperature": pd.to_numeric(item.get("avgTa"), errors="coerce"),
             "precipitation": pd.to_numeric(item.get("sumRn"), errors="coerce")}
            for item in items]


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 발표시각과 지역 코드가 지정된 공식 중기 기온예보를 조회한다.
def official_middle_forecast(issue_time, region_id, key=None):
    body = request_public(MIDDLE_URL,
                          {"serviceKey": key or service_key(), "pageNo": 1,
                           "numOfRows": 100, "dataType": "JSON",
                           "regId": region_id, "tmFc": issue_time})
    return body.get("items", {}).get("item", [])


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 수집 출처·범위·시각을 함께 기록하며 월별 공휴일 CSV를 재사용한다.
def collect_holidays(start, end):
    CACHE.mkdir(parents=True, exist_ok=True)
    months = pd.period_range(start, end, freq="M")
    frames = []
    for month in months:
        path = CACHE / f"holidays_{month.strftime('%Y%m')}.csv"
        if path.is_file():
            rows = pd.read_csv(path, parse_dates=["date"])
        else:
            root = request_public(HOLIDAY_URL,
                                  {"ServiceKey": service_key(), "solYear": month.year,
                                   "solMonth": f"{month.month:02d}", "pageNo": 1,
                                   "numOfRows": 100}, xml=True)
            named = {pd.Timestamp(item.findtext("locdate")): item.findtext("dateName", "")
                     for item in root.findall(".//item")
                     if item.findtext("isHoliday") == "Y" and item.findtext("locdate")}
            dates = pd.date_range(month.start_time, month.end_time, freq="D")
            rows = pd.DataFrame({"date": dates,
                                 "is_holiday": [int(day in named) for day in dates],
                                 "is_substitute_holiday": [int("대체" in named.get(day, ""))
                                                           for day in dates]})
            rows.to_csv(path, index=False, encoding="utf-8-sig")
            (path.with_suffix(".json")).write_text(json.dumps({
                "source": HOLIDAY_URL, "period": str(month),
                "collected_at": datetime.now(timezone.utc).isoformat(),
                "calendar_days": len(rows), "holidays": int(rows.is_holiday.sum()),
            }, ensure_ascii=False, indent=2), encoding="utf-8")
        frames.append(rows)
    result = pd.concat(frames, ignore_index=True).drop_duplicates("date")
    return result.loc[result.date.between(pd.Timestamp(start), pd.Timestamp(end))].copy()


# 담당자: 최윤하 | 날짜: 2026-12-01 | 기능: 지역 매핑 없이 7개 광역 관측소의 관측값을 동일 가중 전국 대표 지표로 집계한다.
def collect_asos(start, end):
    CACHE.mkdir(parents=True, exist_ok=True)
    frames = []
    for station in STATIONS:
        path = CACHE / f"asos_{station}_{start:%Y%m%d}_{end:%Y%m%d}.csv"
        if path.is_file():
            rows = pd.read_csv(path, parse_dates=["date"])
        else:
            rows = pd.DataFrame(official_asos(start, end, station),
                                columns=["date", "station_id", "temperature",
                                         "precipitation"])
            if rows.empty:
                raise RuntimeError("ASOS 관측 데이터가 비어 있습니다")
            rows["date"] = pd.to_datetime(rows["date"])
            rows.to_csv(path, index=False, encoding="utf-8-sig")
            (path.with_suffix(".json")).write_text(json.dumps({
                "source": ASOS_URL, "station_id": station,
                "station_name": STATIONS[station], "start": start.isoformat(),
                "end": end.isoformat(), "collected_at": datetime.now(timezone.utc).isoformat(),
                "rows": len(rows),
            }, ensure_ascii=False, indent=2), encoding="utf-8")
        frames.append(rows)
    raw = pd.concat(frames, ignore_index=True)
    raw["temperature"] = pd.to_numeric(raw.temperature, errors="coerce")
    raw["precipitation"] = pd.to_numeric(raw.precipitation, errors="coerce")
    # 일강수량 공란은 관측 기온이 있는 날에 한해 무강수 0 mm로 처리한다.
    raw.loc[raw.temperature.notna() & raw.precipitation.isna(), "precipitation"] = 0.0
    raw["rain_station"] = (raw.precipitation > 0).astype(float)
    daily = raw.groupby("date").agg(
        mean_temperature=("temperature", "mean"),
        mean_precipitation=("precipitation", "mean"),
        rain_station_ratio=("rain_station", "mean"),
        station_count=("station_id", "nunique"),
    ).reset_index()
    daily.to_csv(CACHE / "asos_national_daily.csv", index=False, encoding="utf-8-sig")
    (CACHE / "asos_national_daily.json").write_text(json.dumps({
        "source": ASOS_URL, "stations": STATIONS, "method": "관측소별 동일 가중 일평균",
        "precipitation_blank": "기온 관측이 있는 날만 무강수 0 mm로 처리",
        "meaning": "거래 지역과 연결되지 않는 전국 대표 지표",
        "start": start.isoformat(), "end": end.isoformat(),
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "station_rows": len(raw), "daily_rows": len(daily),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return daily, raw
