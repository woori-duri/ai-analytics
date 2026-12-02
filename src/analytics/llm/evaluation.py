# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 평가 조건별 중간 결과를 보호하고 구조화 정확도와 비교 그래프를 집계한다.
"""자연어 평가는 원문을 남기고 수치화하지 않는다."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean

from analytics.llm.contracts import ContractError, DIMENSIONS, METRICS, parse_response


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 로컬 원본 모델과 Adapter 파일 내용을 해시해 평가 재개 조건을 고정한다.
def file_tree_sha256(directory: str | Path) -> str:
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"모델 디렉터리가 없습니다: {root}")
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"모델 파일이 없습니다: {root}")
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(str(path.stat().st_size).encode("ascii") + b"\0")
        with path.open("rb") as handle:
            while block := handle.read(8 * 1024 * 1024):
                digest.update(block)
    return digest.hexdigest()


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 모델·데이터·계약·생성 옵션의 재개 식별자를 만든다.
def evaluation_identity(rows: list[dict], model_path: str | Path, adapter_path: str | Path | None,
                        eval_split: str, seed: int, max_new_tokens: int, generation: dict) -> dict:
    model = Path(model_path).expanduser().resolve()
    adapter = Path(adapter_path).expanduser().resolve() if adapter_path is not None else None
    return {"version": 1, "model_path": str(model), "model_sha256": file_tree_sha256(model),
            "adapter_path": str(adapter) if adapter else None,
            "adapter_sha256": file_tree_sha256(adapter) if adapter else None,
            "dataset_sha256": hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest(),
            "contract_sha256": hashlib.sha256(Path(__file__).with_name("contracts.py").read_bytes()).hexdigest(),
            "eval_split": eval_split, "seed": seed, "max_new_tokens": max_new_tokens,
            "generation": generation, "total": len(rows)}


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 완료 결과를 보호하고 동일 식별자의 순서대로 저장된 문항만 재개한다.
def open_evaluation_checkpoint(run_dir: str | Path, prefix: str, rows: list[dict],
                               identity: dict, resume: bool) -> tuple[Path, list[dict], dict | None]:
    base = Path(run_dir)
    manifest = base / f"{prefix}_progress.json"
    partial = base / f"{prefix}_partial.jsonl"
    completed = (base / f"{prefix}_predictions.jsonl", base / f"{prefix}_metrics.json")
    if any(path.exists() for path in completed):
        raise FileExistsError(f"완료된 평가 결과를 덮어쓰지 않습니다: {prefix}")
    if resume:
        if not manifest.is_file() or not partial.is_file():
            raise FileNotFoundError("재개할 평가 체크포인트가 없습니다.")
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved != identity:
            raise ValueError("모델·데이터·프롬프트·생성 설정이 기존 평가와 다릅니다.")
        records = [json.loads(line) for line in partial.read_text(encoding="utf-8").splitlines()]
        if len(records) > len(rows) or any(record.get("prediction", {}).get("id") != rows[index]["id"]
                                           or not isinstance(record.get("rng_state"), dict)
                                           for index, record in enumerate(records)):
            raise ValueError("중간 평가 결과의 문항 순서 또는 RNG 상태가 올바르지 않습니다.")
        return partial, [record["prediction"] for record in records], records[-1]["rng_state"] if records else None
    if manifest.exists() or partial.exists():
        raise FileExistsError("기존 중간 결과가 있습니다. 조건을 확인하고 --resume을 사용하세요.")
    base.mkdir(parents=True, exist_ok=True)
    with manifest.open("x", encoding="utf-8") as handle:
        json.dump(identity, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    partial.open("x", encoding="utf-8").close()
    return partial, [], None


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 문항별 출력과 다음 생성에 필요한 RNG 상태를 즉시 디스크에 확정한다.
def append_evaluation_checkpoint(path: Path, prediction: dict, rng_state: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"prediction": prediction, "rng_state": rng_state}, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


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


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: Validation과 Test의 실제 측정 지표를 분리된 CSV와 비교 그래프로 저장한다.
def compare_metrics(run_dir: str | Path, eval_split: str = "test") -> None:
    if eval_split not in {"validation", "test"}:
        raise ValueError("비교 분할은 validation 또는 test여야 합니다.")
    base = Path(run_dir)
    suffix = "_validation" if eval_split == "validation" else ""
    output_prefix = "validation_" if eval_split == "validation" else ""
    baseline = json.loads((base / f"baseline{suffix}_metrics.json").read_text(encoding="utf-8"))
    finetuned = json.loads((base / f"finetuned{suffix}_metrics.json").read_text(encoding="utf-8"))
    for key in ("model_path", "seed", "max_new_tokens", "generation",
                "test_sha256", "contract_sha256"):
        if baseline[key] != finetuned[key]:
            raise ValueError(f"평가 조건이 일치하지 않습니다: {key}")
    if baseline.get("eval_split", eval_split) != eval_split or finetuned.get("eval_split", eval_split) != eval_split:
        raise ValueError("평가 분할이 비교 요청과 다릅니다.")
    outputs = [base / f"{output_prefix}{name}" for name in ("evaluation_comparison.csv", "evaluation_comparison.png",
                                       "tool_accuracy.csv", "tool_accuracy.png",
                                       "category_accuracy.csv", "category_accuracy.png",
                                       "error_distribution.csv", "error_distribution.png")]
    if any(path.exists() for path in outputs):
        raise FileExistsError("기존 비교 결과를 덮어쓰지 않습니다.")
    names = [key for key, value in baseline.items()
             if isinstance(value, dict) and "success" in value and value.get("value") is not None]
    with (base / f"{output_prefix}evaluation_comparison.csv").open("x", newline="", encoding="utf-8") as handle:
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
    fig.savefig(base / f"{output_prefix}evaluation_comparison.png", dpi=150)
    plt.close(fig)
    if baseline.get("by_tool") and finetuned.get("by_tool"):
        tool_names = sorted(set(baseline["by_tool"]) & set(finetuned["by_tool"]))
        with (base / f"{output_prefix}tool_accuracy.csv").open("x", newline="", encoding="utf-8") as handle:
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
        fig.savefig(base / f"{output_prefix}tool_accuracy.png", dpi=150)
        plt.close(fig)
    category_key = "by_category_intent_or_structure"
    if baseline.get(category_key) and finetuned.get(category_key):
        categories = sorted(set(baseline[category_key]) & set(finetuned[category_key]))
        with (base / f"{output_prefix}category_accuracy.csv").open("x", newline="", encoding="utf-8") as handle:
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
        fig.savefig(base / f"{output_prefix}category_accuracy.png", dpi=150)
        plt.close(fig)
    error_names = ("required_argument_missing", "invalid_enum_output")
    if all(name in baseline and name in finetuned for name in error_names):
        with (base / f"{output_prefix}error_distribution.csv").open("x", newline="", encoding="utf-8") as handle:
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
        fig.savefig(base / f"{output_prefix}error_distribution.png", dpi=150)
        plt.close(fig)
