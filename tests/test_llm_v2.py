# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: v2 데이터 분리와 API 도구 계약 및 평가 분모의 회귀를 검사한다.
"""DB와 GPU가 필요 없는 Phase 2 핵심 검사."""

import json
from pathlib import Path
import unittest

from analytics.llm.contracts import ContractError, parse_response
from analytics.llm.dataset import load_splits
from analytics.llm.evaluation import score_predictions


DATA = Path(__file__).resolve().parents[1] / "data" / "llm" / "v2"


class LlmV2Test(unittest.TestCase):
    # 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 1200건과 독립 Test 분할 및 기존 데이터 재사용 금지를 확인한다.
    def test_splits(self):
        splits = load_splits(DATA)
        self.assertEqual([len(splits[name]) for name in ("train", "validation", "test")], [840, 180, 180])
        self.assertTrue(all(not row["metadata"]["reused_v1"] for part in splits.values() for row in part))

    # 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 실제 API 예측 날짜와 미구현 교차 필터를 계약 경계에서 검사한다.
    def test_contract(self):
        with self.assertRaises(ContractError):
            parse_response({"intent": "tool_call", "tool": "forecast",
                            "arguments": {"metric": "GROSS_SALES", "horizon_days": 7}})
        with self.assertRaises(ContractError):
            parse_response({"intent": "tool_call", "tool": "breakdown",
                            "arguments": {"start_date": "2026-01-01", "end_date": "2026-01-31",
                                          "group_by": ["hour"], "hour": 18}})
        parsed = parse_response({"intent": "tool_call", "tool": "deposits",
                                 "arguments": {"start_date": "2026-01-01", "end_date": "2026-01-31", "pg_id": "PG-A"}})
        self.assertEqual(parsed["tool"], "deposits")

    # 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 거절 응답이 Mock 분석 도구 실행 성공으로 집계되지 않는지 확인한다.
    def test_execution_denominator(self):
        rows = load_splits(DATA)["test"]
        predictions = [{"id": row["id"], "output": json.dumps(row["expected"], ensure_ascii=False),
                        "latency_seconds": 0.1, "generated_tokens": 10, "finish_reason": "eos"} for row in rows]
        metrics = score_predictions(rows, predictions)
        tool_rows = sum(row["expected"]["intent"] == "tool_call" for row in rows)
        self.assertEqual(metrics["mock_tool_execution_success"]["total"], tool_rows)
        self.assertEqual(metrics["mock_tool_execution_success"]["success"], tool_rows)
        self.assertIsNone(metrics["actual_analysis_tool_execution"]["value"])


if __name__ == "__main__":
    unittest.main()
