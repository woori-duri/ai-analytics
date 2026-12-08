# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 기존 금융 도구와 기간 비교 및 결과 참조 계획의 입력을 검증한다.
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ToolName = Literal[
    "get_statistics", "compare_periods", "get_transaction_trend", "forecast_transactions",
    "detect_anomalies", "analyze_merchant_clusters", "analyze_payment_clusters",
    "find_association_rules", "dynamic_analysis",
]
VisualizationType = Literal["auto", "kpi", "line", "bar", "pie", "scatter", "table"]
GroupColumn = Literal[
    "payment_date", "industry", "platform_id", "merchant_id", "payment_status", "payment_method",
    "card_issuer", "card_type", "card_owner_type", "installment_months", "easy_pay_provider",
]
MetricName = Literal[
    "transaction_count", "payment_amount_sum", "payment_amount_mean", "cancel_amount_sum",
    "merchant_count", "platform_count", "net_sales", "cancel_count", "cancel_rate",
]
DERIVED_SUFFIXES = ("_previous", "_difference", "_change_ratio")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ResultReference(StrictModel):
    call_index: int = Field(ge=0, le=3)
    group: Literal["industry", "platform_id", "merchant_id"]
    limit: int = Field(default=1, ge=1, le=5)


class AnalysisToolCall(StrictModel):
    tool_name: ToolName
    arguments: dict = Field(default_factory=dict)
    foreach: ResultReference | None = None


class AnalysisPlan(StrictModel):
    action: Literal["analyze", "clarify", "unsupported"]
    tool_calls: list[AnalysisToolCall] = Field(default_factory=list, max_length=5)
    visualizations: list[VisualizationType] = Field(default_factory=list, max_length=5)
    message: str | None = None

    # 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 분석 요청과 안내 요청의 도구 호출 조건을 구분한다.
    @model_validator(mode="after")
    def validate_action(self):
        if self.action == "analyze":
            if not self.tool_calls or self.message is not None:
                raise ValueError("분석 계획에 유효한 Tool 호출이 필요합니다.")
        elif self.tool_calls or not self.message:
            raise ValueError("실행하지 않는 계획에는 안내가 필요합니다.")
        return self


class PlatformFilter(StrictModel):
    industry: str | None = None
    platform_id: str | None = None


class PeriodFilter(PlatformFilter):
    start_date: date
    end_date: date
    merchant_id: str | None = None


class Trend(PeriodFilter):
    period: Literal["daily", "weekly", "monthly", "quarterly"] = "daily"


class Forecast(PlatformFilter):
    horizon: Literal[7, 30] = 7
    origin_date: date | None = None


class Anomaly(PlatformFilter):
    start_date: date
    end_date: date
    anomaly_type: Literal["payment", "cancel", "both"] = "both"


class DynamicFilters(PeriodFilter):
    payment_status: str | None = None
    payment_method: str | None = None
    card_issuer: str | None = None
    card_type: str | None = None
    card_owner_type: str | None = None
    easy_pay_provider: str | None = None


class DateRange(StrictModel):
    start_date: date
    end_date: date


class MetricCondition(StrictModel):
    metric: str
    operator: Literal["gt", "gte", "lt", "lte", "eq"]
    value: float = Field(allow_inf_nan=False)


class Dynamic(StrictModel):
    filters: DynamicFilters
    group_by: list[GroupColumn] = Field(max_length=3)
    metrics: list[MetricName] = Field(min_length=1, max_length=9)
    sort_by: str | None = None
    comparison: DateRange | Literal["previous"] | None = None
    having: list[MetricCondition] = Field(default_factory=list, max_length=5)
    descending: bool = True
    limit: int = Field(default=50, ge=1, le=100)

    # 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 중복 그룹·지표와 집계에 없는 정렬 기준을 차단한다.
    @model_validator(mode="after")
    def validate_metrics(self):
        if len(set(self.group_by)) != len(self.group_by) or len(set(self.metrics)) != len(self.metrics):
            raise ValueError("그룹과 지표는 각각 한 번만 지정할 수 있습니다.")
        allowed = set(self.metrics)
        if self.comparison:
            allowed.update(metric + suffix for metric in self.metrics for suffix in DERIVED_SUFFIXES)
        if any(metric not in allowed for metric in [self.sort_by, *(item.metric for item in self.having)] if metric is not None):
            raise ValueError("정렬 기준은 분석 지표에 포함되어야 합니다.")
        return self


SCHEMAS = {
    "get_statistics": PeriodFilter,
    "compare_periods": PeriodFilter,
    "get_transaction_trend": Trend,
    "forecast_transactions": Forecast,
    "detect_anomalies": Anomaly,
    "analyze_merchant_clusters": PeriodFilter,
    "analyze_payment_clusters": PeriodFilter,
    "find_association_rules": PeriodFilter,
    "dynamic_analysis": Dynamic,
}


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 도구별 파라미터와 날짜 범위를 검증한다.
def validate_call(call):
    args = SCHEMAS[call.tool_name].model_validate(call.arguments).model_dump(mode="json", exclude_none=True)
    periods = [args.get("filters", args)]
    if isinstance(args.get("comparison"), dict):
        periods.append(args["comparison"])
    for period in periods:
        if "start_date" not in period:
            continue
        start, end = (date.fromisoformat(period[key]) for key in ("start_date", "end_date"))
        if start.year < 1700 or not 0 <= (end - start).days < 366:
            raise ValueError("조회 기간은 최대 366일입니다.")
    return args
