# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 금융 Planner 평가기의 원본 로딩, 점수 계산, DB 비율 검산 및 내부 계측을 모의 데이터로 검증한다.
from contextlib import nullcontext
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from analytics.api import financial_chat
from analytics.api.reports import Period
from scripts import evaluate_financial_planner as evaluator
from test_financial_agent import AS_OF, CURRENT, ENTITIES, payments


class FinancialPlannerEvaluationTests(TestCase):
    def test_legacy_data_and_exact_selection(self):
        cases, identity = evaluator.load_legacy(evaluator.TRAINING / "test.jsonl")
        self.assertEqual(len(cases), 108)
        self.assertEqual(len(identity["source_sha256"]), 64)
        self.assertIn("data_as_of", cases[0].context)
        with TemporaryDirectory() as folder:
            manifest = Path(folder) / "ids.txt"
            manifest.write_text("\n".join(row.id for row in cases[:36]))
            selected, _ = evaluator.load_legacy(evaluator.TRAINING / "test.jsonl", manifest, exact_36=True)
        self.assertEqual([row.id for row in selected], [row.id for row in cases[:36]])

    def test_legacy_scores_and_legacy_schema(self):
        contract = evaluator.contract_check(None)
        self.assertNotIn("foreach", contract["legacy_tool_call_fields"])
        self.assertIn("foreach", contract["current_tool_call_fields"])
        cases, _ = evaluator.load_legacy(evaluator.TRAINING / "test.jsonl")
        planner = Mock(return_value=cases[0].expected)
        row = evaluator.run_legacy(planner, cases[0])
        self.assertTrue(row["tool_accuracy"])
        self.assertTrue(row["argument_accuracy"])
        self.assertNotIn("answer_accuracy", row)
        planner.assert_called_once_with(cases[0].question, cases[0].context["data_as_of"], cases[0].context["industry_map"])

    def test_separate_tool_and_argument_scores(self):
        expected = evaluator.analyze(evaluator.call("get_statistics", **CURRENT))
        actual = evaluator.analyze(evaluator.call("get_statistics", start_date=AS_OF, end_date=AS_OF))
        self.assertTrue(evaluator.plan_score(actual, expected)["tool_accuracy"])
        self.assertFalse(evaluator.plan_score(actual, expected)["argument_accuracy"])

    def test_live_suite_spans_regression_and_compound_intents(self):
        cases = evaluator.live_cases(
            date.fromisoformat(AS_OF), CURRENT, date(2026, 5, 1), ("TEST-A", "TEST-B"),
        )
        self.assertEqual(len({case.id for case in cases}), len(cases))
        categories = {case.category for case in cases}
        self.assertTrue({"outside-scope", "no-data", "independent-periods", "dependent-forecast",
                         "dependent-clusters", "growth-rank", "two-periods"} <= categories)
        for case in cases:
            evaluator.AnalysisPlan.model_validate(case.expected)

    def test_oracle_query_binds_event_dates_in_order(self):
        record = {"amount": Decimal(500), "count": 4, "cohort": 2, "cancel_amount": Decimal(140), "cancel_count": 3}
        with patch.object(evaluator, "report_cursor", return_value=nullcontext(Mock())), \
                patch.object(evaluator, "select", return_value=[record]) as select:
            found = evaluator.oracle_rows(evaluator.Scope(), CURRENT)
        self.assertEqual(found, {None: record})
        paid = (date(2026, 6, 8), date(2026, 6, 14))
        canceled = (datetime(2026, 6, 7, 15), datetime(2026, 6, 14, 15))
        self.assertEqual(select.call_args.args[5],
                         (*paid, *paid, *paid, canceled[1], *canceled, *canceled, *paid, *canceled))

    def test_live_evaluation_captures_retry_and_compares_final_kpis(self):
        app = FastAPI()
        app.include_router(financial_chat.router)
        client = TestClient(app)
        case = evaluator.Case("stats", "kpi", "기본 결제 통계", evaluator.analyze(
            evaluator.call("get_statistics", **CURRENT)), oracle="kpi")
        planner = Mock(side_effect=["bad plan", case.expected])
        frame = payments().loc[lambda data: data["payment_date"].le(AS_OF) | data["canceled_at"].le(AS_OF)]
        with patch.object(financial_chat, "observation", return_value=(
                date.fromisoformat(AS_OF), ENTITIES, {}, Period.model_validate(CURRENT))), \
                patch.object(financial_chat, "RemotePlanner", return_value=planner), \
                patch("analytics.financial_tools.facts", return_value=(frame, None)), \
                patch.object(evaluator, "oracle_rows", return_value={None: {
                    "amount": 500, "count": 4, "cancel_amount": 140, "cancel_count": 3,
                }}), patch.dict("os.environ", {"ANALYTICS_PLANNER_KEY": "mock-planner", "ANALYTICS_INTERNAL_KEY": "mock-gateway"}):
            result = evaluator.run_live(client, case, "mock-gateway")
        self.assertFalse(result["planner_first_plan_valid"])
        self.assertTrue(result["planner_plan_valid"])
        self.assertTrue(result["argument_accuracy"])
        self.assertTrue(result["db_oracle_match"])
        self.assertEqual(result["planner_calls"], 2)
        self.assertEqual(result["tool_runs"], 1)
        for name in ("observation", "planner", "validation", "tools", "answer", "fastapi_total"):
            self.assertGreater(result["timings_ms"][name], 0, name)
        self.assertEqual(evaluator.summarize([result])["retried_cases"], 1)

    # 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: MySQL이 Decimal로 반환한 취소율 분수와 JSON 비율을 비교한다.
    def test_cancel_rate_oracle_accepts_float_representation(self):
        expected = evaluator.analyze(evaluator.call(
            "dynamic_analysis", filters=CURRENT, group_by=["platform_id"], metrics=["cancel_rate"],
        ))
        case = evaluator.Case("rate", "dynamic", "플랫폼별 취소율", expected, oracle="dynamic")
        rows = {"TEST-A": {"cohort": Decimal(1), "count": Decimal(3)}}
        payload = {"status": "success", "tables": [{"rows": [{"platform_id": "TEST-A", "cancel_rate": 1 / 3}]}]}
        with patch.object(evaluator, "oracle_rows", return_value=rows):
            self.assertTrue(evaluator.check_answer(case, payload, {}))
            payload["tables"][0]["rows"][0]["cancel_rate"] = 0.3
            self.assertFalse(evaluator.check_answer(case, payload, {}))
