# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 검증된 거래 집계와 모델 결과로 한국어 답변, 대상별 후속 분석 및 차트를 구성한다.
from collections import Counter
import json
import re

import pandas as pd

from analytics.financial_agent import STATISTIC_FIELDS, aggregate_fields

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
    for suffix, description in (("_change_ratio", " 증감률"), ("_previous", " · 비교 기간"), ("_difference", " 차이")):
        if field.endswith(suffix):
            return label(field.removesuffix(suffix)) + description
    return LABELS.get(field, field)


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 결측치와 모델의 Pandas 결과를 JSON 자료형으로 변환한다.
def safe_json(value):
    if isinstance(value, pd.DataFrame):
        return json.loads(value.to_json(orient="records", date_format="iso"))
    if isinstance(value, (list, tuple)):
        return [safe_json(item) for item in value]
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
                               "format": "percent" if y in ("cancel_rate", "cancel_rate_previous", "share") or y.endswith("_change_ratio") else "number"})


MONEY_FIELDS = {"gross_sales", "net_sales", "payment_amount_sum", "payment_amount_mean", "cancel_amount_sum"}


def formatted(metric, value):
    if metric.endswith("_change_ratio") or metric in ("cancel_rate", "cancel_rate_previous", "share"):
        return f"{value:.2%}"
    if metric == "cancel_rate_difference":
        return f"{value * 100:,.2f}%p"
    if metric.removesuffix("_difference").removesuffix("_previous") in MONEY_FIELDS:
        return f"{float(value):,.0f}원"
    return f"{value:,.2f}".rstrip("0").rstrip(".") if isinstance(value, float) else f"{value:,}"


def dates_for(arguments, metadata=None):
    selected = arguments.get("filters", arguments)
    source = metadata or selected
    if source.get("start_date") and source.get("end_date"):
        return f" ({source['start_date']}~{source['end_date']})"
    return ""


def entity_label(row, key):
    value = row.get(key)
    if value is None:
        return "미분류"
    if key in ("platform_id", "merchant_id"):
        return row.get(key.replace("_id", "_name")) or f"{label(key)} {value}"
    return str(value)


def target_label(row, keys):
    return " · ".join(entity_label(row, key) for key in keys if key in row)


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 선별 조건을 실제 지표와 비교 기준을 사용해 한국어로 표현한다.
def condition_label(condition):
    field = condition["metric"]
    value = condition["value"]
    op = condition["operator"]
    if field.endswith("_difference") and value == 0 and op in ("lt", "gt"):
        direction = "감소" if op == "lt" else "증가"
        return f"{label(field.removesuffix('_difference'))} {direction}"
    operator = {"gt": "초과", "gte": "이상", "lt": "미만", "lte": "이하", "eq": "일치"}
    return f"{label(field)} {formatted(field, value)} {operator[op]}"


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 조건별 선별과 순위의 실제 수치를 설명하고 비교 가능한 지표를 시각화한다.
def display_dynamic(out, title, data, result, arguments, visualizations):
    keys = result["group_by"]
    metrics = result["metrics"]
    sort_by = result.get("sort_by")
    focus = sort_by or metrics[0]
    x = "payment_date" if keys == ["payment_date"] else "group"
    data = [{**row, "group": target_label(row, keys)} for row in data]
    known = [row for row in data if row.get(focus) is not None]
    metadata = result["metadata"]
    window = dates_for(arguments, metadata).strip(" ()")
    period = f"{window} 조회에서 " if window else ""
    compare = metadata.get("previous_start_date")
    if compare:
        period = f"{window} 기간을 {compare}~{metadata['previous_end_date']} 기간과 비교했습니다. "
    conditions = arguments.get("having", [])
    if conditions:
        reason = " 및 ".join(condition_label(item) for item in conditions)
        groups = " · ".join(label(key) for key in keys)
        subject = f"{groups} " if groups else ""
        if not keys:
            values = ", ".join(f"{label(field)} {formatted(field, data[0][field])}"
                               for field in metrics if data[0].get(field) is not None)
            summary = f"{period}전체 집계값({values})이 {reason} 조건을 충족했습니다."
        elif result.get("truncated"):
            summary = f"{period}{reason} 조건을 충족한 {subject}중 {len(data):,}개를 표에 표시했습니다."
        else:
            summary = f"{period}{reason} 조건을 모두 충족한 {subject}수는 {len(data):,}개입니다."
    else:
        summary = period
    if sort_by and keys and known:
        ordered = ", ".join(
            f"{rank}위 {row['group']}({formatted(focus, row[focus])})"
            for rank, row in enumerate(known[:3], 1)
        )
        direction = "낮은" if not arguments.get("descending", True) else "높은"
        phrase = f"{label(focus)} 기준 {direction} 순으로 {ordered}입니다."
        summary = " ".join(filter(None, (summary.rstrip(), phrase)))
    elif conditions:
        names = ", ".join(row["group"] for row in data[:3] if row["group"])
        if names:
            qualifier = " 등" if len(data) > 3 or result.get("truncated") else ""
            summary += f" 선별 대상은 {names}{qualifier}입니다."
    elif not keys:
        values = ", ".join(f"{label(field)} {formatted(field, data[0][field])}"
                           for field in metrics if data[0].get(field) is not None)
        summary = f"{period}집계값은 {values}입니다." if values else f"{period}집계 가능한 값이 없습니다."
        if sort_by and sort_by not in metrics and data[0].get(sort_by) is not None:
            summary += f" {label(sort_by)} {formatted(sort_by, data[0][sort_by])}입니다."
    elif known:
        high = max(known, key=lambda row: row[focus])
        scope = "표에 표시된 " if result.get("truncated") else ""
        summary = f"{period}{scope}{label(focus)} 최댓값은 {high['group']}의 {formatted(focus, high[focus])}입니다."
        low = min(known, key=lambda row: row[focus])
        if low[focus] != high[focus]:
            out["insights"].append(f"표에 표시된 {label(focus)} 최솟값은 {low['group']}의 {formatted(focus, low[focus])}입니다.")
    else:
        summary = f"{period}확인할 수 있는 {label(focus)} 값이 없습니다."

    if compare:
        fields = list(dict.fromkeys([
            next((metric for metric in metrics if focus == metric or focus.startswith(metric + "_")), metrics[0]),
            *(metric for metric in metrics if any(item["metric"] == metric or
                item["metric"].startswith(metric + "_") for item in conditions)),
        ]))
        for index, row in enumerate(data[:3 if conditions else 1]):
            details = []
            for field in fields:
                current, previous = row.get(field), row.get(field + "_previous")
                if current is None or previous is None:
                    continue
                ratio = row.get(field + "_change_ratio")
                if field == "cancel_rate":
                    change = f" ({(current - previous) * 100:+.2f}%p)"
                else:
                    change = f" ({ratio:+.2%})" if ratio is not None else ""
                details.append(f"{label(field)} {formatted(field, previous)} → {formatted(field, current)}{change}")
            if details:
                change = f"{row['group'] or '전체'}의 비교 기간 대비 변화는 " + ", ".join(details) + "입니다."
                if conditions and index == 0:
                    summary += f" {change}"
                else:
                    out["insights"].append(change)

    if keys:
        kind = "line" if x == "payment_date" else "bar"
        chart_rows = sorted(data, key=lambda row: row.get(x) or "") if kind == "line" else data
        if compare and kind == "bar":
            derived = [focus, *(
                field.removesuffix("_difference") + "_change_ratio"
                if field.endswith("_difference") and field not in (focus, "cancel_rate_difference") else field
                for field in (item["metric"] for item in conditions)
            )]
            for field in dict.fromkeys(derived):
                if field not in metrics:
                    add_chart(out, title + " · " + label(field), chart_rows, x, field, kind=kind)
            for field in metrics:
                paired = []
                for row in data:
                    paired.extend([
                        {"group": row["group"] + " · 비교", field: row.get(field + "_previous")},
                        {"group": row["group"] + " · 현재", field: row.get(field)},
                    ])
                add_chart(out, title + " · 기간 비교 · " + label(field), paired, "group", field, kind="bar")
        else:
            for field in dict.fromkeys([focus, *metrics]):
                add_chart(out, title + " · " + label(field), chart_rows, x, field, kind=kind)
        if "pie" in visualizations and len(keys) == 1 and x != "payment_date" and not result["truncated"]:
            field = next((metric for metric in metrics if metric in ("payment_amount_sum", "transaction_count")), None)
            total = sum(row.get(field) or 0 for row in data) if field else 0
            if total > 0:
                rows = [{**row, "share": (row.get(field) or 0) / total} for row in data]
                add_chart(out, title + " · 조회 결과 내 " + label(field) + " 비중", rows, x, "share", kind="bar")
    elif compare:
        for field in metrics:
            add_chart(out, title + " · " + label(field), [
                {"period": "현재", field: data[0].get(field)},
                {"period": "비교", field: data[0].get(field + "_previous")},
            ], "period", field, kind="bar")

    add_table(out, title, [{key: value for key, value in row.items() if key != "group"} for row in data],
              result.get("truncated", False))
    return summary


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 분석 종류별 집계 수치와 실제 행에서 답변과 시각화 데이터를 구성한다.
def display_tool(out, name, result, arguments, visualizations, requested_statistics=()):
    data = result.get("data")
    title = TOOL_LABELS[name]
    selected = arguments.get("filters", arguments)
    entities = target_label(selected, ("industry", "platform_id", "merchant_id"))
    if entities:
        title += f" · {entities}"
    if name == "dynamic_analysis":
        return display_dynamic(out, title, data, result, arguments, visualizations)
    window = dates_for(arguments)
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
        if requested_statistics:
            values = []
            for metric in requested_statistics:
                field = STATISTIC_FIELDS.get(metric)
                value = data.get(field)
                if value is None:
                    continue
                shown = formatted(metric, value)
                if metric in ("transaction_count", "cancel_count"):
                    shown += "건"
                values.append(f"{label(metric)} {shown}")
            if values:
                return f"{title}{window}의 조회 결과는 {', '.join(values)}입니다."
        if data.get("cancel_rate") is not None:
            return (f"{title}{window}의 취소율은 {data['cancel_rate']:.2%}이며, "
                    f"원승인 결제금액은 {data['gross_sales']:,}원입니다.")
        return f"{title}{window}에서 원승인 결제금액은 {data['gross_sales']:,}원, 거래는 {data['transaction_count']:,}건입니다."
    if name == "detect_anomalies":
        add_table(out, title, data["alerts"], data["alert_count"] > len(data["alerts"]))
        if data["alert_count"] == len(data["alerts"]):
            days = Counter(str(row["date"]) for row in data["alerts"])
            add_chart(out, title + " · 탐지일별 경보",
                      [{"date": day, "count": count} for day, count in sorted(days.items())],
                      "date", "count", gap=True)
        if data["alert_count"] and data["alert_count"] == len(data["alerts"]):
            families = Counter(row.get("family") for row in data["alerts"])
            if families.keys() <= {"payment", "cancel"}:
                out["insights"].append(f"{entities or '조회 범위'}의 경보는 결제 패턴 {families['payment']:,}개, 취소율 {families['cancel']:,}개입니다.")
        if data["alert_count"]:
            out["insights"].append("경보는 모델이 감지한 패턴 변화를 나타냅니다.")
        return f"{title}{window}에서 평가 구간 {data['scored_windows']:,}개 중 경보 {data['alert_count']:,}개가 탐지됐습니다."
    if name == "find_association_rules":
        add_table(out, title, data["rules"], data["rule_count"] > len(data["rules"]))
        return f"{title}{window}의 결제 표본 {data['sample_count']:,}건으로 연관규칙 {data['rule_count']:,}개를 찾았습니다."
    if name == "compare_periods":
        add_table(out, title, [{**row, "metric": label(row["metric"])} for row in data])
        gross = next(row for row in data if row["metric"] == "gross_sales")
        add_chart(out, title + " · 원승인 결제금액", [
            {"period": "현재", "gross_sales": gross["current"]},
            {"period": "직전", "gross_sales": gross["previous"]},
        ], "period", "gross_sales", kind="bar")
        growth = gross["growth_rate"]
        comparison = f"직전 기간 대비 {growth:+,.2f}%입니다." if growth is not None else "직전 기간과의 증감률은 산출할 수 없습니다."
        return f"{title}{window}의 원승인 결제금액은 {gross['current']:,}원이며 {comparison}"
    add_table(out, title, data, result.get("truncated", False))
    if name == "get_transaction_trend":
        for field in ("gross_sales", "transaction_count"):
            add_chart(out, title + " · " + label(field), data, "period_date", field)
        sales = sum(row["gross_sales"] for row in data)
        count = sum(row["transaction_count"] for row in data)
        return f"{title}{window}의 합계는 원승인 {sales:,}원, {count:,}건이며 {len(data):,}개 구간으로 집계했습니다."
    if name == "forecast_transactions":
        series = {}
        for row in data:
            series.setdefault(row["series_id"], []).append(row)
        for rows in list(series.values())[:10]:
            group = target_label(
                {key: rows[0].get(key) for key in ("industry", "platform_id") if rows[0].get(key)
                 and rows[0][key] != selected.get(key)},
                ("industry", "platform_id"),
            )
            for field in ("gross_sales", "transaction_count"):
                chart_title = " · ".join(filter(None, (title, group, label(field))))
                add_chart(out, chart_title, rows, "date", field, gap=True)
        if len(series) == 1:
            amounts = sum(int(row["gross_sales"]) for row in data)
            count = sum(row["transaction_count"] for row in data)
            subject = f"{entities}의 " if entities else ""
            out["insights"].append(f"{subject}예측 기간 합계 추정치는 결제금액 {amounts:,}원, 거래 {count:,}건입니다.")
        if len(series) > 10:
            out["insights"].append("예측 차트에는 최대 10개 계열을 표시합니다.")
        metadata = result["metadata"]
        return (
            f"실제 데이터 기준일은 {metadata['through']}입니다. "
            f"{title} 대상 기간은 {metadata['target_start_date']}부터 {metadata['target_end_date']}까지입니다 (KST). "
            "표와 차트는 모델 추정치입니다."
        )
    if name in ("analyze_merchant_clusters", "analyze_payment_clusters"):
        add_chart(out, title, data, "name", "count", kind="bar")
        largest = max(data, key=lambda row: row["count"])
        unit = "개 입점사" if name == "analyze_merchant_clusters" else "건의 결제"
        detail = ""
        if largest.get("avg_payment_amount") is not None:
            detail = f" 이 군집의 평균 결제금액은 {float(largest['avg_payment_amount']):,.0f}원입니다."
        if largest.get("cancel_rate_14d") is not None:
            detail += f" 14일 취소율 평균은 {largest['cancel_rate_14d']:.2%}입니다."
        return (f"{title}{window}에서 {len(data):,}개 군집을 확인했습니다. "
                f"가장 큰 ‘{largest['name']}’ 군집의 규모는 {largest['count']:,}{unit}입니다." + detail)
    return f"{title}{window} 결과 {len(data):,}행을 조회했습니다."


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 성공·부분 성공·데이터 부족·분석 오류를 실제 실행 상태로 결정한다.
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
    follow_ups = {}
    target_limits = {}
    failures = []
    empty_selection = None
    for item in state["results"]:
        name, arguments, result, status = (item[key] for key in ("tool", "arguments", "result", "status"))
        if item.get("target_limit"):
            target_limits[name] = item["target_limit"]
        out["metadata"]["tool_statuses"].append({
            "tool": name, "status": status, "arguments": arguments,
            "metadata": result.get("metadata"), "reason": result.get("reason"),
        })
        if status == "READY":
            chart_offset = len(out["charts"])
            table_offset = len(out["tables"])
            visualizations = plan.get("visualizations", [])
            requested_statistics = aggregate_fields(state["question"])[0] if state.get("context_resolved") else ()
            summary = display_tool(out, name, result, arguments, visualizations, requested_statistics)
            if (set(visualizations) == {"table"} and len(out["tables"]) > table_offset
                    and re.search(r"표로|표만|표\s*형태|테이블로", state.get("question", ""))):
                del out["charts"][chart_offset:]
            if item.get("target"):
                targets = target_label(item["target"], item["target"])
                follow_ups.setdefault(name, []).append(targets)
                out["insights"].append(summary)
            else:
                completed.append(summary)
            out["insights"].extend(result.get("notes", []))
        else:
            reason = result.get("reason")
            if reason == "NO_MATCHING_GROUPS":
                conditions = arguments.get("having", [])
                if conditions:
                    labels = " 및 ".join(condition_label(condition) for condition in conditions)
                    empty_selection = f"조회 기간{dates_for(arguments)}에 {labels} 조건을 모두 충족한 대상이 없습니다."
            if reason == "NO_REFERENCE_TARGET" and status == "NO_DATA" and empty_selection:
                continue
            failures.append(status)
            message = "조회·분석에 필요한 데이터가 부족합니다." if status == "NO_DATA" else "분석을 완료하지 못했습니다."
            if result.get("reason") == "ROW_LIMIT":
                message = "조회 한도를 초과했습니다. 기간 또는 분석 대상을 좁혀 주세요."
            if result.get("reason") == "NO_REFERENCE_TARGET":
                message = "선행 분석에서 사용할 수 있는 대상을 확보하지 못했습니다."
            if result.get("reason") == "EXECUTION_BUDGET":
                message = "요청의 실행 한도에 도달했습니다."
            targets = item.get("target", {})
            target = target_label(targets, targets)
            out["insights"].append(" · ".join(filter(None, (TOOL_LABELS[name], target, message))))
    if completed or follow_ups:
        out["status"] = "partial" if failures else "success"
        if follow_ups:
            by_target = {}
            for name, targets in follow_ups.items():
                topic = "추가 지표 집계" if name == "dynamic_analysis" else TOOL_LABELS[name]
                by_target.setdefault(tuple(targets), []).append(topic)
            for targets, labels in by_target.items():
                completed.append(
                    f"선행 집계에서 확인한 {', '.join(targets)}의 {' · '.join(labels)} 결과를 함께 제공합니다."
                )
        if target_limits:
            for name, limit in target_limits.items():
                out["insights"].append(f"요청별 한도에 따라 표의 처음 {limit}개 대상에 {TOOL_LABELS[name]} 분석을 시도했습니다.")
        if empty_selection:
            completed.append(empty_selection)
        if failures:
            completed.append("일부 분석을 완료하지 못했습니다. 항목별 사유는 인사이트에 표시했습니다.")
        out["summary"] = " ".join(completed)
    elif failures and all(status == "NO_DATA" for status in failures):
        out["status"] = "no_data"
        out["summary"] = empty_selection or "요청 범위에 분석 가능한 데이터가 없습니다."
        if empty_selection and any(call.get("foreach") for call in plan["tool_calls"]):
            out["summary"] += " 조건에 맞는 대상이 없어 후속 분석을 건너뛰었습니다."
    else:
        out["summary"] = "요청한 분석을 완료하지 못했습니다."
    out["insights"] = list(dict.fromkeys(out["insights"]))
    return out
