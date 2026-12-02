# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 동일 조건 평가의 구조화 성공과 유형·도구·인자 오류를 분리 집계한다.
"""자연어 평가는 원문을 남기고 수치화하지 않는다."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import mean

from analytics.llm.contracts import ContractError, DIMENSIONS, METRICS, parse_response


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 관측된 성공 건수와 적용 가능한 표본 수를 함께 저장한다.
def ratio(success: int, total: int) -> dict:
    return {"success": success, "total": total,
            "value": success / total if total else None}


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 중첩된 분석 기간 필드까지 개별 인자 정확도로 계산한다.
def argument_fields(arguments: dict, prefix: str = "") -> dict:
    result = {}
    for key, value in arguments.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            result.update(argument_fields(value, name))
        else:
            result[name] = value
    return result


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 원본 응답에서 허용 목록 밖의 지표·기간·집계 코드를 후처리 없이 판별한다.
def has_invalid_enum(tool: object, arguments: object) -> bool:
    if not isinstance(arguments, dict):
        return False
    if tool in {"forecast", "public_fusion_report"}:
        return ("metric" in arguments and arguments["metric"] not in ("GROSS_SALES", "TRANSACTION_COUNT") or
                "horizon_days" in arguments and arguments["horizon_days"] not in (7, 30))
    if tool in {"payments", "settlements"}:
        return "group_by" in arguments and arguments["group_by"] not in ("DAY", "WEEK", "MONTH", "QUARTER")
    if tool == "dynamic_statistics":
        metrics = arguments.get("metrics")
        groups = arguments.get("group_by")
        return (isinstance(metrics, list) and any(type(x) is not str or x not in METRICS for x in metrics) or
                isinstance(groups, list) and any(type(x) is not str or x not in DIMENSIONS for x in groups) or
                "aggregation" in arguments and arguments["aggregation"] not in ("SUM", "COUNT", "AVG", "MIXED") or
                "comparison" in arguments and arguments["comparison"] not in (None, "PREVIOUS_PERIOD", "WEEKDAY_VS_WEEKEND", "PREVIOUS_PERIOD_OPPOSING"))
    return False


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 추가 질문의 문구가 달라도 의도와 필수 정보가 맞으면 구조화 성공으로 판정한다.
def structured_success(actual: dict | None, expected: dict) -> bool:
    if not isinstance(actual, dict) or actual.get("intent") != expected["intent"]:
        return False
    if expected["intent"] == "tool_call":
        return actual.get("tool") == expected["tool"] and actual.get("arguments") == expected["arguments"]
    if expected["intent"] == "clarify":
        missing = actual.get("missing")
        return isinstance(missing, list) and all(type(x) is str for x in missing) and set(missing) == set(expected["missing"])
    return expected["intent"] == "unsupported"


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 원본 생성과 계약 검증 후의 정확도를 별도로 집계한다.
def score_predictions(rows: list[dict], predictions: list[dict]) -> dict:
    if len(rows) != len(predictions):
        raise ValueError("테스트셋과 예측 수가 다릅니다.")
    counts = {key: [0, 0] for key in (
        "json_validity", "intent_accuracy", "tool_selection_raw",
        "tool_selection_validated", "argument_exact_raw", "argument_exact_validated",
        "argument_field_raw", "argument_field_validated", "unsupported_accuracy",
        "clarification_accuracy",
        "structured_task_success_raw", "structured_task_success_validated",
        "mock_tool_execution_success", "required_argument_missing", "invalid_enum_output")}
    categories, tools = {}, {}
    for row, item in zip(rows, predictions):
        if row["id"] != item["id"]:
            raise ValueError("예측 순서 또는 ID가 다릅니다.")
        expected = row["expected"]
        structured = expected["intent"] != "explain"
        try:
            raw = json.loads(item["output"])
            raw = raw if isinstance(raw, dict) else None
        except (ValueError, TypeError):
            raw = None
        try:
            checked = parse_response(raw) if raw is not None else None
        except (ContractError, TypeError, ValueError):
            checked = None
        cat = categories.setdefault(row["category"], [0, 0])
        cat[1] += 1
        cat[0] += (checked is not None and checked.get("intent") == "explain") if expected["intent"] == "explain" else structured_success(checked, expected)
        if structured:
            counts["json_validity"][1] += 1
            counts["json_validity"][0] += raw is not None
            for stage, actual in (("raw", raw), ("validated", checked)):
                key = f"structured_task_success_{stage}"
                counts[key][1] += 1
                counts[key][0] += structured_success(actual, expected)
        counts["intent_accuracy"][1] += 1
        counts["intent_accuracy"][0] += raw is not None and raw.get("intent") == expected["intent"]
        if expected["intent"] == "tool_call":
            tool_counts = tools.setdefault(expected["tool"], {"selection": [0, 0], "arguments": [0, 0]})
            tool_counts["selection"][1] += 1
            tool_counts["selection"][0] += checked is not None and checked.get("tool") == expected["tool"]
            tool_counts["arguments"][1] += 1
            tool_counts["arguments"][0] += checked is not None and checked.get("arguments") == expected["arguments"]
            counts["mock_tool_execution_success"][1] += 1
            counts["mock_tool_execution_success"][0] += checked is not None and checked.get("intent") == "tool_call"
            arguments_raw = raw.get("arguments") if isinstance(raw, dict) else None
            expected_fields = argument_fields(expected["arguments"])
            actual_fields_raw = argument_fields(arguments_raw) if isinstance(arguments_raw, dict) else {}
            counts["required_argument_missing"][1] += len(expected_fields)
            counts["required_argument_missing"][0] += sum(field not in actual_fields_raw for field in expected_fields)
            counts["invalid_enum_output"][1] += 1
            counts["invalid_enum_output"][0] += raw is not None and has_invalid_enum(raw.get("tool"), arguments_raw)
            for stage, actual in (("raw", raw), ("validated", checked)):
                tool_key = f"tool_selection_{stage}"
                exact_key = f"argument_exact_{stage}"
                field_key = f"argument_field_{stage}"
                counts[tool_key][1] += 1
                counts[tool_key][0] += actual is not None and actual.get("tool") == expected["tool"]
                counts[exact_key][1] += 1
                arguments = actual.get("arguments") if isinstance(actual, dict) else None
                counts[exact_key][0] += arguments == expected["arguments"]
                actual_fields = argument_fields(arguments) if isinstance(arguments, dict) else {}
                for field, value in argument_fields(expected["arguments"]).items():
                    counts[field_key][1] += 1
                    counts[field_key][0] += field in actual_fields and actual_fields[field] == value
        if expected["intent"] == "unsupported":
            counts["unsupported_accuracy"][1] += 1
            counts["unsupported_accuracy"][0] += checked is not None and checked["intent"] == "unsupported"
        if expected["intent"] == "clarify":
            counts["clarification_accuracy"][1] += 1
            counts["clarification_accuracy"][0] += structured_success(checked, expected)
    times = sorted(item["latency_seconds"] for item in predictions)
    return {
        **{key: ratio(*value) for key, value in counts.items()},
        "by_category_intent_or_structure": {key: ratio(*value) for key, value in categories.items()},
        "by_tool": {key: {name: ratio(*value) for name, value in values.items()}
                    for key, values in tools.items()},
        "generated_tokens": {"mean": mean(item.get("generated_tokens", 0) for item in predictions) if predictions else None,
                             "total": sum(item.get("generated_tokens", 0) for item in predictions)},
        "finish_reasons": {reason: sum(item.get("finish_reason") == reason for item in predictions)
                           for reason in {item.get("finish_reason", "unknown") for item in predictions}},
        "numerical_faithfulness": {"success": None, "total": 0, "value": None,
                                   "reason": "실제 분석 API 결과를 평가하지 않았습니다."},
        "actual_analysis_tool_execution": {"success": None, "total": 0, "value": None,
                                           "reason": "Mock 평가에서 실제 API 또는 DB를 호출하지 않았습니다."},
        "natural_language_review_count": sum(row["expected"]["intent"] == "explain" for row in rows),
        "latency_seconds": {"mean": mean(times) if times else None,
                            "p95": times[max(0, math.ceil(.95 * len(times)) - 1)] if times else None,
                            "total": len(times)},
        "peak_allocated_vram_bytes": max((item.get("peak_allocated_vram_bytes", 0) for item in predictions), default=0),
        "peak_reserved_vram_bytes": max((item.get("peak_reserved_vram_bytes", 0) for item in predictions), default=0),
    }


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 동일한 실험의 실제 측정 지표만 CSV와 비교 그래프로 저장한다.
def compare_metrics(run_dir: str | Path) -> None:
    base = Path(run_dir)
    baseline = json.loads((base / "baseline_metrics.json").read_text(encoding="utf-8"))
    finetuned = json.loads((base / "finetuned_metrics.json").read_text(encoding="utf-8"))
    for key in ("model_path", "seed", "max_new_tokens", "generation",
                "test_sha256", "contract_sha256"):
        if baseline[key] != finetuned[key]:
            raise ValueError(f"평가 조건이 일치하지 않습니다: {key}")
    outputs = [base / name for name in ("evaluation_comparison.csv", "evaluation_comparison.png",
                                       "tool_accuracy.csv", "tool_accuracy.png",
                                       "category_accuracy.csv", "category_accuracy.png",
                                       "error_distribution.csv", "error_distribution.png")]
    if any(path.exists() for path in outputs):
        raise FileExistsError("기존 비교 결과를 덮어쓰지 않습니다.")
    names = [key for key, value in baseline.items()
             if isinstance(value, dict) and "success" in value and value.get("value") is not None]
    with (base / "evaluation_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "baseline", "finetuned", "baseline_n", "finetuned_n"])
        for name in names:
            writer.writerow([name, baseline[name]["value"], finetuned[name]["value"],
                             baseline[name]["total"], finetuned[name]["total"]])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5))
    x = list(range(len(names)))
    ax.bar([i - .2 for i in x], [baseline[n]["value"] for n in names], .4, label="baseline")
    ax.bar([i + .2 for i in x], [finetuned[n]["value"] for n in names], .4, label="finetuned")
    ax.set_xticks(x, names, rotation=45, ha="right")
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(base / "evaluation_comparison.png", dpi=150)
    plt.close(fig)
    if baseline.get("by_tool") and finetuned.get("by_tool"):
        tool_names = sorted(set(baseline["by_tool"]) & set(finetuned["by_tool"]))
        with (base / "tool_accuracy.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["tool", "baseline_selection", "finetuned_selection",
                             "baseline_arguments", "finetuned_arguments"])
            for name in tool_names:
                writer.writerow([name, baseline["by_tool"][name]["selection"]["value"],
                                 finetuned["by_tool"][name]["selection"]["value"],
                                 baseline["by_tool"][name]["arguments"]["value"],
                                 finetuned["by_tool"][name]["arguments"]["value"]])
        fig, ax = plt.subplots(figsize=(12, 5))
        points = range(len(tool_names))
        ax.bar([i - .2 for i in points], [baseline["by_tool"][n]["selection"]["value"] for n in tool_names], .4, label="baseline")
        ax.bar([i + .2 for i in points], [finetuned["by_tool"][n]["selection"]["value"] for n in tool_names], .4, label="finetuned")
        ax.set_xticks(list(points), tool_names, rotation=55, ha="right")
        ax.set_ylim(0, 1)
        ax.legend()
        fig.tight_layout()
        fig.savefig(base / "tool_accuracy.png", dpi=150)
        plt.close(fig)
    category_key = "by_category_intent_or_structure"
    if baseline.get(category_key) and finetuned.get(category_key):
        categories = sorted(set(baseline[category_key]) & set(finetuned[category_key]))
        with (base / "category_accuracy.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["category", "baseline", "finetuned"])
            for name in categories:
                writer.writerow([name, baseline[category_key][name]["value"],
                                 finetuned[category_key][name]["value"]])
        fig, ax = plt.subplots(figsize=(12, 5))
        points = range(len(categories))
        ax.bar([i - .2 for i in points], [baseline[category_key][n]["value"] for n in categories], .4, label="baseline")
        ax.bar([i + .2 for i in points], [finetuned[category_key][n]["value"] for n in categories], .4, label="finetuned")
        ax.set_xticks(list(points), categories, rotation=50, ha="right")
        ax.set_ylim(0, 1)
        ax.legend()
        fig.tight_layout()
        fig.savefig(base / "category_accuracy.png", dpi=150)
        plt.close(fig)
    error_names = ("required_argument_missing", "invalid_enum_output")
    if all(name in baseline and name in finetuned for name in error_names):
        with (base / "error_distribution.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["error", "baseline_count", "finetuned_count"])
            for name in error_names:
                writer.writerow([name, baseline[name]["success"], finetuned[name]["success"]])
        fig, ax = plt.subplots()
        points = range(len(error_names))
        ax.bar([i - .2 for i in points], [baseline[n]["success"] for n in error_names], .4, label="baseline")
        ax.bar([i + .2 for i in points], [finetuned[n]["success"] for n in error_names], .4, label="finetuned")
        ax.set_xticks(list(points), error_names, rotation=30, ha="right")
        ax.legend()
        fig.tight_layout()
        fig.savefig(base / "error_distribution.png", dpi=150)
        plt.close(fig)
