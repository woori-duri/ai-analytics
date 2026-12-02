# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: v2 데이터의 실제 API 정합성·누수·중복·산술·민감정보와 도구 커버리지를 독립 점검한다.
"""생성기 상수를 사용하지 않는 오프라인 품질 검사."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
from difflib import SequenceMatcher
import inspect
import json
from pathlib import Path
import re

from analytics.api import main as api
from analytics.llm.contracts import parse_response
from analytics.statistics import PAYMENT_DIMENSIONS


API_FUNCTIONS = {
    "summary": api.summary, "payments": api.payments, "settlements": api.settlements,
    "deposits": api.deposits, "industries": api.industries, "platforms": api.platforms,
    "merchants": api.merchants, "payment_methods": api.payment_methods,
    "breakdown": api.breakdown, "forecast": api.predictions,
    "anomalies": api.anomalies, "anomaly_detail": api.anomaly_detail,
    "merchant_clusters": api.merchant_clusters, "payment_clusters": api.payment_clusters,
}
EXPECTED_COUNTS = {
    "finance_business": (84, 18, 18), "basic_statistics": (126, 27, 27),
    "dynamic_statistics": (210, 45, 45), "forecast": (70, 15, 15),
    "public_fusion": (56, 12, 12), "anomaly": (70, 15, 15),
    "clustering": (56, 12, 12), "interpretation": (84, 18, 18),
    "unsupported_security_clarify": (84, 18, 18),
}
SPLITS = ("train", "validation", "test")


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 질문의 표면상 숫자와 날짜를 제거해 반복 문형을 찾는다.
def normalized(question):
    return re.sub(r"\s+", "", re.sub(r"\d+(?:\.\d+)?", "#", question))


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 생성기와 독립된 API 함수·차원·수치 규칙으로 데이터의 실패 사례를 수집한다.
def audit(directory: str | Path, legacy_dir: str | Path = "data/llm") -> dict:
    base = Path(directory)
    rows = {split: [json.loads(line) for line in (base / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
            for split in SPLITS}
    failures = []
    category_counts = {name: tuple(sum(row["category"] == name for row in rows[split]) for split in SPLITS)
                       for name in EXPECTED_COUNTS}
    for name, expected in EXPECTED_COUNTS.items():
        if category_counts[name] != expected:
            failures.append(f"{name}: 수량 {category_counts[name]}")
    groups = defaultdict(set)
    questions = defaultdict(list)
    tools = Counter()
    fields = Counter()
    coverage = {name: Counter() for name in ("metrics", "group_by", "filters", "comparison", "aggregation", "horizon_days")}
    v1_test = [json.loads(line)["question"] for line in (Path(legacy_dir) / "test.jsonl").read_text(encoding="utf-8").splitlines()]
    old_normal = {normalized(question) for question in v1_test}
    patterns = re.compile(r"(?:\b\d{6}-?\d{7}\b|\b\d{3}-?\d{2,4}-?\d{4}\b|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")
    for split, items in rows.items():
        for row in items:
            key = row["id"]
            groups[row["scenario_group"]].add(split)
            questions[normalized(row["question"])].append((split, key))
            if normalized(row["question"]) in old_normal:
                failures.append(f"{key}: v1 Test 정규화 질문 중복")
            if patterns.search(json.dumps(row, ensure_ascii=False)):
                failures.append(f"{key}: 민감정보 형태")
            if row.get("metadata", {}).get("reused_v1") is not False:
                failures.append(f"{key}: 출처 기록")
            try:
                parsed = parse_response(row["expected"])
            except (ValueError, TypeError) as exc:
                failures.append(f"{key}: 계약 {exc}")
                continue
            if parsed["intent"] == "tool_call":
                tool = parsed["tool"]
                args = parsed["arguments"]
                tools[tool] += split == "train"
                fields.update(args.keys())
                if split == "train" and tool == "dynamic_statistics":
                    coverage["metrics"].update(args["metrics"])
                    coverage["group_by"].update(args["group_by"])
                    coverage["filters"].update(args["filters"].keys())
                    coverage["comparison"].update([str(args["comparison"])])
                    coverage["aggregation"].update([args["aggregation"]])
                if split == "train" and tool in {"forecast", "public_fusion_report"}:
                    coverage["horizon_days"].update([str(args["horizon_days"])])
                if tool in API_FUNCTIONS:
                    signature = inspect.signature(API_FUNCTIONS[tool])
                    if set(args) - set(signature.parameters):
                        failures.append(f"{key}: API 인자 불일치")
                if tool == "breakdown" and (set(args) & {"region", "hour", "weekday", "card_type", "payment_method"}):
                    failures.append(f"{key}: 실행 거부 필터")
                if tool in {"breakdown", "dynamic_statistics"}:
                    dimensions = args["group_by"]
                    if any(dimension not in PAYMENT_DIMENSIONS for dimension in dimensions):
                        failures.append(f"{key}: 실제 교차 분석 차원 불일치")
                dates = args.get("period", args)
                if "start_date" in dates:
                    if date.fromisoformat(dates["start_date"]) > date.fromisoformat(dates["end_date"]):
                        failures.append(f"{key}: 날짜 역전")
            if row["category"] == "interpretation":
                numbers = re.findall(r"(?:이전|현재) (\d+)", row["question"])
                pct = re.search(r"([\d.]+)%", row["expected"]["answer"])
                if len(numbers) != 2 or not pct or abs(float(pct.group(1)) - abs((int(numbers[1]) - int(numbers[0])) / int(numbers[0]) * 100)) > .011:
                    failures.append(f"{key}: 산술 불일치")
    for group, assigned in groups.items():
        if len(assigned) != 1:
            failures.append(f"{group}: 분할 누수")
    repeated = {key: items for key, items in questions.items() if len(items) > 1}
    for key, items in repeated.items():
        failures.append(f"정규화 중복 {items[:3]}")
    all_rows = [row for items in rows.values() for row in items]
    near_old = []
    for row in all_rows:
        if any(SequenceMatcher(None, normalized(row["question"]), normalized(old)).ratio() >= .88 for old in v1_test):
            near_old.append(row["id"])
    if near_old:
        failures.append(f"v1 Test 유사 질문 {near_old[:20]}")
    near_cross_split = []
    for category in EXPECTED_COUNTS:
        selected = {split: [(row["id"], normalized(row["question"])) for row in rows[split]
                            if row["category"] == category] for split in SPLITS}
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
            for left_id, left_text in selected[left]:
                for right_id, right_text in selected[right]:
                    if min(len(left_text), len(right_text)) / max(len(left_text), len(right_text)) < .9:
                        continue
                    score = SequenceMatcher(None, left_text, right_text).ratio()
                    if score >= .94:
                        near_cross_split.append({"left": left_id, "right": right_id, "similarity": round(score, 3)})
    return {"passed": not failures, "failures": failures,
            "counts": {name: list(values) for name, values in category_counts.items()},
            "split_sizes": {name: len(items) for name, items in rows.items()},
            "train_tools": dict(tools), "argument_fields": dict(fields),
            "train_parameter_coverage": {name: dict(counts) for name, counts in coverage.items()},
            "representative_examples": {name: {split: next(row for row in rows[split] if row["category"] == name)
                                               for split in SPLITS} for name in EXPECTED_COUNTS},
            "scenario_groups": len(groups), "normalized_question_duplicates": len(repeated),
            "v1_test_near_matches": len(near_old),
            "cross_split_near_matches": len(near_cross_split),
            "cross_split_near_examples": near_cross_split[:30],
            "human_review": "금융 용어·모호성·설명 문장의 의미 정확도는 수동 검토 필요"}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/llm/v2")
    parser.add_argument("--legacy-dir", default="data/llm")
    args = parser.parse_args()
    result = audit(args.data_dir, args.legacy_dir)
    Path(args.data_dir, "quality_report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key not in {"failures", "representative_examples"}} | {"failures": result["failures"][:25]}, ensure_ascii=False))
    if not result["passed"]:
        raise SystemExit(1)
