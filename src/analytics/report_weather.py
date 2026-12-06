# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 예측 기준일에 이용 가능했던 공공 기상 관측과 예보를 제공한다.
"""Weather inputs for report inference."""

from functools import lru_cache
import logging
import os

import pandas as pd
import requests

from analytics import transaction_forecast as forecast

LOG = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def live_forecast(origin, cache_hour):
    summary, _ = forecast.get_gfs_future_forecast(origin, timeout=2)
    return summary


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 기준일 이후에 공개된 자료를 제외하고 예측에 사용할 관측과 예보를 고른다.
def weather_inputs(origin):
    observed = None
    observed_file = os.getenv("ANALYTICS_WEATHER_OBSERVATIONS")
    if observed_file:
        try:
            dates = ["date", "available_at"]
            observed = pd.read_csv(observed_file, usecols=dates + forecast.WEATHER_SOURCE_COLUMNS)
            for name in dates:
                observed[name] = pd.to_datetime(observed[name], errors="raise")
            observed[forecast.WEATHER_SOURCE_COLUMNS] = observed[forecast.WEATHER_SOURCE_COLUMNS].apply(
                pd.to_numeric, errors="raise",
            )
            observed = observed.loc[
                observed["available_at"].le(origin) & observed["date"].lt(origin)
            ].sort_values("date")
            if (
                not observed["date"].is_unique
                or not observed["available_at"].is_monotonic_increasing
                or not observed["date"].diff().dropna().eq(pd.Timedelta(days=1)).all()
            ):
                raise ValueError("Invalid daily weather coverage")
        except (OSError, ValueError, TypeError):
            LOG.warning("Weather observations are unavailable")
            observed = None

    archive_file = os.getenv("ANALYTICS_WEATHER_FORECASTS")
    if archive_file:
        try:
            dates = ["origin_date", "target_date", "retrieved_at"]
            archived = pd.read_csv(archive_file, usecols=dates + forecast.FUTURE_WEATHER_VALUES)
            for name in dates:
                archived[name] = pd.to_datetime(archived[name], errors="raise")
            archived[forecast.FUTURE_WEATHER_VALUES] = archived[forecast.FUTURE_WEATHER_VALUES].apply(
                pd.to_numeric, errors="raise",
            )
            archived = archived.loc[
                archived["origin_date"].eq(origin)
                & archived["target_date"].between(origin, origin + pd.Timedelta(days=6))
                & archived["retrieved_at"].le(origin)
            ].sort_values("retrieved_at").drop_duplicates("target_date", keep="last")
            if not archived.empty:
                return observed, archived
        except (OSError, ValueError, TypeError):
            LOG.warning("Archived weather forecasts are unavailable")

    now = pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None)
    if origin == now.normalize():
        try:
            return observed, live_forecast(origin, now.floor("h"))
        except (requests.RequestException, ValueError, TypeError, KeyError, AssertionError):
            LOG.warning("Live weather forecasts are unavailable")

    return observed, None
