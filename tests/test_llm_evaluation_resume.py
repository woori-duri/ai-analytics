# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 평가 체크포인트의 조건 일치·순서·기존 결과 보호와 Validation 그래프 생성을 검증한다.
"""GPU와 모델 설치 없이 실행하는 평가 재개 검사."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from analytics.llm.evaluation import (append_evaluation_checkpoint, compare_metrics,
                                      evaluation_identity, open_evaluation_checkpoint)


class EvaluationResumeTest(unittest.TestCase):
    # 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 문항 중간 저장 뒤 동일 설정만 재개하도록 검사한다.
    def test_checkpoint_identity_and_order(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model"
            model.mkdir()
            (model / "config.json").write_text("{}", encoding="utf-8")
            rows = [{"id": "one", "question": "첫째"}, {"id": "two", "question": "둘째"}]
            generation = {"do_sample": False}
            identity = evaluation_identity(rows, model, None, "validation", 42, 256, generation)
            partial, previous, state = open_evaluation_checkpoint(root, "baseline_validation", rows, identity, False)
            self.assertEqual(previous, [])
            self.assertIsNone(state)
            append_evaluation_checkpoint(partial, {"id": "one", "output": "{}"}, {"cpu": "AA==", "cuda": []})
            _, previous, state = open_evaluation_checkpoint(root, "baseline_validation", rows, identity, True)
            self.assertEqual([row["id"] for row in previous], ["one"])
            self.assertEqual(state["cpu"], "AA==")
            with self.assertRaises(ValueError):
                open_evaluation_checkpoint(root, "baseline_validation", rows,
                                           {**identity, "seed": 43}, True)
            for field, changed in (("dataset_sha256", "different-data"),
                                   ("contract_sha256", "different-prompt"),
                                   ("generation", {"do_sample": True})):
                with self.assertRaises(ValueError):
                    open_evaluation_checkpoint(root, "baseline_validation", rows,
                                               {**identity, field: changed}, True)
            (model / "config.json").write_text("{\"changed\":true}", encoding="utf-8")
            changed_model = evaluation_identity(rows, model, None, "validation", 42, 256, generation)
            with self.assertRaises(ValueError):
                open_evaluation_checkpoint(root, "baseline_validation", rows, changed_model, True)
            (root / "baseline_validation_metrics.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                open_evaluation_checkpoint(root, "baseline_validation", rows, identity, True)

    # 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: Validation 비교 결과를 Test 파일과 분리해 생성하고 재실행 덮어쓰기를 거부한다.
    def test_validation_comparison(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            common = {"model_path": "model", "seed": 42, "max_new_tokens": 256,
                      "generation": {"do_sample": False}, "test_sha256": "rows",
                      "contract_sha256": "contract"}
            baseline = {**common, "intent_accuracy": {"success": 2, "total": 4, "value": .5}}
            finetuned = {**common, "intent_accuracy": {"success": 3, "total": 4, "value": .75}}
            (root / "baseline_validation_metrics.json").write_text(json.dumps(baseline), encoding="utf-8")
            (root / "finetuned_validation_metrics.json").write_text(json.dumps(finetuned), encoding="utf-8")
            compare_metrics(root, "validation")
            self.assertTrue((root / "validation_evaluation_comparison.png").is_file())
            self.assertFalse((root / "evaluation_comparison.png").exists())
            with self.assertRaises(FileExistsError):
                compare_metrics(root, "validation")


if __name__ == "__main__":
    unittest.main()
