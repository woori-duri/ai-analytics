# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 금융 LLM 데이터 분리와 읽기 전용 도구 검증 및 평가 분모를 검사한다.
"""GPU와 DB 없이 실행하는 PoC 계약 검사."""

import json
from pathlib import Path
import unittest

from analytics.llm.cli import parser
from analytics.llm.contracts import ContractError, execute_mock, parse_response
from analytics.llm.dataset import load_splits
from analytics.llm.evaluation import score_predictions


DATA = Path(__file__).resolve().parents[1] / "data" / "llm"


class LlmPocTest(unittest.TestCase):
    # 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 데이터셋의 고정 분할과 정답 계약을 확인한다.
    def test_dataset_splits(self):
        splits = load_splits(DATA)
        self.assertEqual([len(splits[x]) for x in ("train", "validation", "test")],
                         [70, 10, 20])

    # 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: Mock 출력에 DB 조회로 오인할 수 없는 표시가 붙는지 확인한다.
    def test_mock_and_validation(self):
        request = {"intent": "tool_call", "tool": "dynamic_statistics",
                   "arguments": {"metrics": ["총결제액"], "group_by": ["platform_id"],
                                 "filters": {}, "period": {"start_date": "2026-11-01",
                                                           "end_date": "2026-11-30"},
                                 "aggregation": "SUM", "comparison": None}}
        result = execute_mock(request, authorize=lambda tool, args: True)
        self.assertEqual(result["source"], "MOCK_NOT_DB")
        self.assertEqual(result["request"]["arguments"]["metrics"], ["gross_sales"])
        request["arguments"]["group_by"] = ["age"]
        with self.assertRaises(ContractError):
            execute_mock(request)
        with self.assertRaises(ContractError):
            parse_response('{"intent":"tool_call","tool":"sql","arguments":{}}')
        with self.assertRaises(ContractError):
            parse_response({"intent": "tool_call", "tool": "industries", "arguments": {}})
        with self.assertRaises(ContractError):
            parse_response({"intent": "tool_call", "tool": "forecast",
                            "arguments": {"metric": "GROSS_SALES", "horizon_days": 14}})

    # 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 평가에서 구조화 지표의 분모와 원본·검증 후 결과를 구분한다.
    def test_metric_denominators(self):
        rows = load_splits(DATA)["test"]
        predictions = [{"id": row["id"], "output": json.dumps(row["expected"], ensure_ascii=False),
                        "latency_seconds": 1.0} for row in rows]
        metrics = score_predictions(rows, predictions)
        self.assertEqual(metrics["intent_accuracy"]["total"], 20)
        self.assertEqual(metrics["json_validity"]["total"], 14)
        self.assertEqual(metrics["json_validity"]["success"], 14)
        self.assertIsNone(metrics["numerical_faithfulness"]["value"])

    # 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 평가와 학습 단계가 GPU 허용 옵션과 메모리 한도를 받는지 확인한다.
    def test_cli_gpu_options(self):
        for stage, fraction in (("baseline", .5), ("smoke-train", .6),
                                ("train", .6), ("finetuned", .5)):
            args = parser().parse_args([stage, "--run-dir", "artifacts/llm/example",
                                        "--model-path", "models/Qwen3-1.7B",
                                        "--allow-training-gpu", "--memory-fraction", str(fraction)])
            self.assertTrue(args.allow_training_gpu)
            self.assertEqual(args.memory_fraction, fraction)


if __name__ == "__main__":
    unittest.main()
