# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 실제 금융 도구 결과를 분석 답변, KPI, 차트와 표로 변환한다.
from collections import Counter
import json

import pandas as pd

TOOL_LABELS = {
    "get_statistics": "기본 통계", "compare_periods": "기간 비교",
    "get_transaction_trend": "거래 추이", "forecast_transactions": "미래 예측",
    "detect_anomalies": "이상징후", "analyze_merchant_clusters": "입점사 군집",
    "analyze_payment_clusters": "결제 패턴 군집", "find_association_rules": "연관규칙",
    "dynamic_analysis": "맞춤형 분석",
}
KPI_LABELS = {
    "gross_sales": "원승인 결제금액", "transaction_count": "거래건수", "cancel_sales": "취소액",
    "cancel_count": "취소건수", "net_sales": "순매출", "avg_payment_amount": "평균 결제금액",
    "active_platforms": "활성 플랫폼 수", "active_merchants": "활성 입점사 수", "cancel_rate": "취소율",
}

LABELS = {
    **KPI_LABELS,
    "date": "일자", "period_date": "집계일", "industry": "업종", "platform_id": "플랫폼",
    "merchant_id": "입점사", "metric": "지표", "current": "이번 기간", "previous": "직전 기간",
    "difference": "차이", "growth_rate": "증감률(%)", "cancel_rate": "취소율",
    "cluster": "군집", "name": "군집명", "count": "건수", "family": "유형", "score": "점수",
    "antecedent": "조건", "consequent": "결과", "lift": "향상도", "support": "지지도",
    "confidence": "신뢰도", "payment_amount_sum": "결제금액 합계", "payment_amount_mean": "평균 결제금액",
    "cancel_amount_sum": "취소금액 합계", "merchant_count": "입점사 수", "platform_count": "플랫폼 수",
}


def label(field):
    for suffix, description in (("_change_ratio", " 증감률"), ("_previous", " · 직전 기간")):
        if field.endswith(suffix):
            return label(field.removesuffix(suffix)) + description
    return LABELS.get(field, field)


# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 결측치와 모델의 Pandas 결과를 JSON 자료형으로 변환한다.
def safe_json(value):
    if isinstance(value, pd.DataFrame):
        return json.loads(value.to_json(orient="records", date_format="iso"))
    if isinstance(value, dict):
        return {key: safe_json(item) for key, item in value.items()}
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "item"):
        return safe_json(value.item())
    return value


def response(status, summary, as_of=None):
    return {
        "status": status, "summary": summary, "kpis": [], "charts": [], "tables": [], "insights": [],
        "metadata": {"data_as_of": as_of, "data_source": "MYSQL", "timezone": "Asia/Seoul",
                     "currency": "KRW", "tool_statuses": []},
    }


def add_table(out, title, rows, truncated=False):
    if rows:
        columns = list(rows[0])
        out["tables"].append({
            "title": title, "columns": [{"key": field, "label": label(field)} for field in columns],
            "rows": rows[:100], "truncated": truncated or len(rows) > 100,
        })


def add_chart(out, title, rows, x, y, *, kind="line", gap=False):
    # 한 계열에 같은 날짜가 겹치지 않도록 예측 계열은 호출부에서 나눈다.
    points = [{"x": str(row[x]), "y": row[y]} for row in rows if row.get(x) is not None and row.get(y) is not None]
    if points:
        out["charts"].append({"title": title, "type": kind, "points": points, "show_gaps": gap,
                               "format": "percent" if y == "cancel_rate" else "number"})


# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 분석 종류별 집계 수치와 실제 행에서 답변과 시각화 데이터를 구성한다.
def display_tool(out, name, result, arguments):
    data = result.get("data")
    title = TOOL_LABELS[name]
    selected = arguments.get("filters", arguments)
    entities = " · ".join(str(selected[key]) for key in ("industry", "platform_id", "merchant_id") if key in selected)
    if entities:
        title += f" · {entities}"
    if name == "get_statistics":
        for field, value in data.items():
            if field in KPI_LABELS and value is not None:
                if field == "cancel_rate":
                    value, unit = value * 100, "%"
                elif field.endswith("sales") or field == "avg_payment_amount":
                    unit = "원"
                else:
                    unit = "건" if field.endswith("count") else "개"
                out["kpis"].append({"label": label(field), "value": value, "unit": unit, "title": title})
        return f"{title}에서 원승인 결제금액은 {data['gross_sales']:,}원, 거래는 {data['transaction_count']:,}건입니다."
    if name == "detect_anomalies":
        add_table(out, title, data["alerts"], data["alert_count"] > len(data["alerts"]))
        if data["alert_count"] == len(data["alerts"]):
            days = Counter(str(row["date"]) for row in data["alerts"])
            add_chart(out, title + " · 탐지일별 경보",
                      [{"date": day, "count": count} for day, count in sorted(days.items())],
                      "date", "count", gap=True)
        out["insights"].append("탐지 결과는 모델이 표시한 이상징후입니다.")
        return f"{title}에서 평가 구간 {data['scored_windows']:,}개 중 경보 {data['alert_count']:,}개가 탐지됐습니다."
    if name == "find_association_rules":
        add_table(out, title, data["rules"], data["rule_count"] > len(data["rules"]))
        return f"{title}에서 결제 표본 {data['sample_count']:,}건으로 연관규칙 {data['rule_count']:,}개를 찾았습니다."
    if name == "compare_periods":
        data = [{**row, "metric": label(row["metric"])} for row in data]
    add_table(out, title, data, result.get("truncated", False))
    if name == "get_transaction_trend":
        for field in ("gross_sales", "transaction_count"):
            add_chart(out, title + " · " + label(field), data, "period_date", field)
        return f"{title}를 {len(data):,}개 집계 구간으로 표시했습니다."
    if name == "forecast_transactions":
        series = {}
        for row in data:
            series.setdefault(row["series_id"], []).append(row)
        for rows in list(series.values())[:10]:
            group = " · ".join(value for value in (rows[0]["industry"], rows[0]["platform_id"]) if value)
            for field in ("gross_sales", "transaction_count"):
                chart_title = " · ".join(filter(None, (title, group, label(field))))
                add_chart(out, chart_title, rows, "date", field, gap=True)
        if len(series) > 10:
            out["insights"].append("예측 차트에는 최대 10개 계열을 표시합니다.")
        metadata = result["metadata"]
        return f"{title} 기간은 {metadata['target_start_date']}부터 {metadata['target_end_date']}까지이며, 표와 차트는 모델 추정치입니다."
    if name in ("analyze_merchant_clusters", "analyze_payment_clusters"):
        add_chart(out, title, data, "name", "count", kind="bar")
    if name == "dynamic_analysis" and len(result["group_by"]) == 1:
        x = result["group_by"][0]
        for field in result["metrics"]:
            add_chart(out, title + " · " + label(field), data, x, field, kind="line" if x == "payment_date" else "bar")
    return f"{title} 결과 {len(data):,}행을 조회했습니다."


# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 성공·부분 성공·데이터 부족·분석 오류를 실제 실행 상태로 결정한다.
def present(state):
    as_of = state["data_as_of"]
    if state.get("error"):
        return response("error", state["error"], as_of)
    plan = state.get("plan")
    if not plan:
        return response("error", "분석 계획을 확인하지 못했습니다. 기간과 대상을 구체적으로 입력해 주세요.", as_of)
    if plan["action"] != "analyze":
        message = state.get("verified_message") or (
            "조회 기간, 대상 및 필요한 지표를 질문에 함께 입력해 주세요."
            if plan["action"] == "clarify" else "현재 금융 AI 도구로 처리할 수 없는 요청입니다."
        )
        return response(plan["action"], message, as_of)
    out = response("error", "", as_of)
    out["metadata"]["attempts"] = state["attempts"]
    completed = []
    failures = []
    for item in state["results"]:
        name, arguments, result, status = (item[key] for key in ("tool", "arguments", "result", "status"))
        out["metadata"]["tool_statuses"].append({
            "tool": name, "status": status, "arguments": arguments,
            "metadata": result.get("metadata"), "reason": result.get("reason"),
        })
        if status == "READY":
            completed.append(display_tool(out, name, result, arguments))
            out["insights"].extend(result.get("notes", []))
        else:
            failures.append(status)
            message = "조회·분석에 필요한 데이터가 부족합니다." if status == "NO_DATA" else "분석을 완료하지 못했습니다."
            if result.get("reason") == "ROW_LIMIT":
                message = "조회 한도를 초과했습니다. 기간 또는 분석 대상을 좁혀 주세요."
            out["insights"].append(TOOL_LABELS[name] + " · " + message)
    if completed:
        out["status"] = "partial" if failures else "success"
        out["summary"] = " ".join(completed)
    elif failures and all(status == "NO_DATA" for status in failures):
        out["status"], out["summary"] = "no_data", "요청 범위에 분석 가능한 데이터가 없습니다."
    else:
        out["summary"] = "요청한 분석을 완료하지 못했습니다."
    return out
