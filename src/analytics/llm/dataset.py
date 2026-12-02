# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 금융 분석 데이터셋의 분리·계약·토큰 길이를 검증하고 학습 입력으로 변환한다.
"""DB 없이 사용하는 고정 분할 JSONL 데이터셋."""

from __future__ import annotations

import json
from pathlib import Path

from analytics.llm.contracts import SYSTEM_PROMPT, parse_response

SPLITS = ("train", "validation", "test")


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: JSONL 레코드의 고정 분할과 시나리오 중복 및 정답 계약을 확인한다.
def load_splits(directory: str | Path) -> dict[str, list[dict]]:
    base = Path(directory)
    metadata = json.loads((base / "metadata.json").read_text(encoding="utf-8"))
    categories = metadata["categories"]
    result = {}
    ids, questions, group_splits = set(), set(), {}
    for split in SPLITS:
        path = base / f"{split}.jsonl"
        rows = []
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            try:
                row = json.loads(line)
                if set(row) not in ({"id", "category", "scenario_group", "question", "expected"},
                                    {"id", "category", "scenario_group", "question", "expected", "metadata"}):
                    raise ValueError("레코드 필드가 올바르지 않습니다.")
                if not all(type(row[k]) is str and row[k].strip() for k in ("id", "category", "scenario_group", "question")):
                    raise ValueError("필수 텍스트가 비었습니다.")
                if row["id"] in ids or row["question"] in questions or row["scenario_group"] in group_splits and group_splits[row["scenario_group"]] != split:
                    raise ValueError("질문 중복 또는 시나리오 그룹 누수입니다.")
                if "metadata" in row and (not isinstance(row["metadata"], dict) or type(row["metadata"].get("reused_v1")) is not bool):
                    raise ValueError("재사용 출처 메타데이터가 올바르지 않습니다.")
                if row["category"] not in categories:
                    raise ValueError("알 수 없는 유형입니다.")
                parse_response(row["expected"], legacy=metadata.get("version") == "poc-1")
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            ids.add(row["id"])
            questions.add(row["question"])
            group_splits[row["scenario_group"]] = split
            rows.append(row)
        result[split] = rows
    for category, counts in categories.items():
        actual = tuple(sum(row["category"] == category for row in result[split]) for split in SPLITS)
        if actual != tuple(counts):
            raise ValueError(f"{category} 분할 수가 {actual}로 올바르지 않습니다.")
    if sum(map(len, result.values())) != metadata["total"]:
        raise ValueError("데이터셋 총 건수가 메타데이터와 다릅니다.")
    return result


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 학습과 평가에 동일한 Qwen3 비사고형 채팅 프롬프트를 만든다.
def prompt_text(tokenizer, question: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT},
         {"role": "user", "content": question}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 답변 토큰이 마스킹되거나 잘리지 않도록 모든 학습 예제를 사전 검사한다.
def sft_examples(tokenizer, rows: list[dict], max_length: int) -> list[dict]:
    examples = []
    for row in rows:
        answer = json.dumps(row["expected"], ensure_ascii=False, separators=(",", ":"))
        prompt = prompt_text(tokenizer, row["question"])
        full = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": row["question"]},
             {"role": "assistant", "content": answer}],
            tokenize=False, add_generation_prompt=False, enable_thinking=False,
        )
        if not full.startswith(prompt):
            raise ValueError(f"{row['id']}: 채팅 템플릿의 프롬프트 접두부가 다릅니다.")
        completion = full[len(prompt):]
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
        if not completion_ids or len(full_ids) > max_length or len(prompt_ids) >= len(full_ids):
            raise ValueError(f"{row['id']}: 정답이 비었거나 {max_length} 토큰을 초과합니다.")
        examples.append({"prompt": prompt, "completion": completion})
    return examples


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 로컬 토크나이저로 학습·평가 문맥의 실제 최대 토큰 길이를 확인한다.
def token_lengths(tokenizer, rows: list[dict]) -> dict:
    lengths = []
    for row in rows:
        answer = json.dumps(row["expected"], ensure_ascii=False, separators=(",", ":"))
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": row["question"]},
                    {"role": "assistant", "content": answer}]
        full = tokenizer.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=False, enable_thinking=False)
        lengths.append((row["id"], len(tokenizer(full, add_special_tokens=False)["input_ids"])))
    longest = max(lengths, key=lambda item: item[1])
    return {"samples": len(lengths), "max_tokens": longest[1], "longest_id": longest[0],
            "above_512": sum(count > 512 for _, count in lengths)}
