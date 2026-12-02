# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 동일한 테스트셋의 구조화 응답 정확도와 자원 사용량을 계산하고 비교한다.
"""자연어 평가는 원문을 남기고 수치화하지 않는다."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import mean

from analytics.llm.contracts import ContractError, parse_response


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
        "structured_task_success_raw", "structured_task_success_validated")}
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
        "numerical_faithfulness": {"success": None, "total": 0, "value": None,
                                   "reason": "실제 분석 API 결과를 평가하지 않았습니다."},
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
