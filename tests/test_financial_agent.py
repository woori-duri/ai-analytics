# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 모의 Planner와 결제 표본으로 복합 분석 보정, 실제 결과 대상 전달 및 API 호환성을 검증한다.
from contextlib import ExitStack
from datetime import date
import json
import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pandas as pd

from analytics import financial_tools
from analytics.api import financial_chat
from analytics.api.reports import Period, Scope, access_scope, filters
from analytics.financial_agent import build_agent, build_entity_guard
from analytics.financial_contract import AnalysisPlan, validate_call
from analytics.financial_response import present, safe_json


CURRENT = {"start_date": "2026-06-08", "end_date": "2026-06-14"}
AS_OF = "2026-06-14"
ENTITIES = [
    {"industry": "IND-A", "platform_id": "PLAT-A", "merchant_id": "SHOP"},
    {"industry": "IND-B", "platform_id": "PLAT-B", "merchant_id": "SHOP"},
    {"industry": "IND-A", "platform_id": "PLAT-Z", "merchant_id": "SHOP-Z"},
]


def tool(name, arguments=None, **options):
    return {"tool_name": name, "arguments": arguments or {}, **options}


def dynamic(**options):
    return tool("dynamic_analysis", {
        "filters": CURRENT, "group_by": ["platform_id"], "metrics": ["payment_amount_sum"], **options,
    })


# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 승인일·취소일과 중복 입점사 코드 사례가 있는 테스트 결제 자료를 구성한다.
def payments():
    rows = [
        (0, 1, "2026-06-02", None, 300, 0),
        (1, 0, "2026-06-03", None, 100, 0),
        (2, 2, "2026-06-03", None, 0, 0),
        (3, 0, "2026-06-08", "2026-06-10", 200, 80),
        (4, 1, "2026-06-09", None, 150, 0),
        (5, 2, "2026-06-09", "2026-06-09", 50, 10),
        (6, 0, "2026-05-20", "2026-06-08", 100, 50),
        (7, 0, "2026-06-14", "2026-06-15", 100, 90),
    ]
    frame = pd.DataFrame([
        {"transaction_key": str(key), **ENTITIES[entity], "payment_date": paid, "payment_at": paid,
         "canceled_at": canceled, "payment_amount": amount, "cancel_amount": refund,
         "service_completed_at": None, "payment_method": "CARD", "card_issuer": "TEST"}
        for key, entity, paid, canceled, amount, refund in rows
    ])
    for column in ("payment_date", "payment_at", "canceled_at", "service_completed_at"):
        frame[column] = pd.to_datetime(frame[column])
    return frame


class FinancialAgentTests(unittest.TestCase):
    def setUp(self):
        self.frame = payments()
        self.stack = self.enterContext(ExitStack())
        self.facts = self.stack.enter_context(patch.object(financial_tools, "facts", side_effect=self.read_facts))

    def read_facts(self, scope, period, *, include_cancellations=False):
        where = filters(scope, period)
        dates = self.frame["payment_date"]
        start, end = pd.Timestamp(period.start_date), pd.Timestamp(period.end_date)
        mask = dates.between(start, end)
        if include_cancellations:
            mask |= self.frame["canceled_at"].between(start, end)
        for name, value in where.items():
            mask &= self.frame[name].eq(value)
        return self.frame.loc[mask].copy(), None

    def run_plan(self, calls, question="분석 결과를 보여줘", *, visuals=(), scope=None, default=None, overrides=None):
        scope = scope or Scope()
        planner = Mock(return_value={"action": "analyze", "tool_calls": calls, "visualizations": list(visuals)})
        execution = financial_tools.registry(scope, date.fromisoformat(AS_OF), question)
        execution.update(overrides or {})
        def check_scope(name, args):
            filters(scope, Period.model_validate({**CURRENT, **args.get("filters", args)}))
        graph = build_agent(
            planner, execution, AnalysisPlan.model_validate, validate_call, safe_json, present, check_scope,
            build_entity_guard(pd.DataFrame(ENTITIES), {"IND-A": "테스트업종A", "IND-B": "테스트업종B"}),
        )
        result = graph.invoke({"question": question, "data_as_of": AS_OF, "industry_map": {}, "default_period": default})
        return result["response"], planner

    def test_nine_legacy_tools(self):
        ready = lambda data, **metadata: Mock(model_dump=Mock(return_value={
            "status": "READY", "data": data, "metadata": metadata,
        }))
        cases = {
            "forecast_transactions": ("get_forecast_report", ready([
                {"date": "2026-06-15", "gross_sales": "100", "transaction_count": 2, "series_id": "total",
                 "industry": None, "platform_id": None, "level": "total"},
            ], through=AS_OF, target_start_date="2026-06-15", target_end_date="2026-06-21"), {}),
            "detect_anomalies": ("get_anomaly_report", ready({"alerts": [], "alert_count": 0, "scored_windows": 7}), CURRENT),
            "analyze_merchant_clusters": ("get_merchant_report", ready([{"name": "A", "count": 1}]), CURRENT),
            "analyze_payment_clusters": ("get_payment_report", ready([{"name": "B", "count": 2}]), CURRENT),
            "find_association_rules": ("get_association_report", ready({"sample_count": 3, "rule_count": 0, "rules": []}), CURRENT),
        }
        for name, (method, result, args) in cases.items():
            with self.subTest(name=name):
                if name in financial_tools.MODEL_TOOLS:
                    with patch.dict(financial_tools.MODEL_TOOLS, {name: Mock(return_value=result)}):
                        response, _ = self.run_plan([tool(name, args)])
                else:
                    with patch.object(financial_tools.models, method, return_value=result):
                        response, _ = self.run_plan([tool(name, args)])
                self.assertEqual(response["status"], "success")
                self.assertEqual(response["metadata"]["tool_statuses"][0]["tool"], name)
        for call in (tool("get_statistics", CURRENT), tool("compare_periods", CURRENT),
                     tool("get_transaction_trend", CURRENT), dynamic()):
            with self.subTest(call=call):
                response, _ = self.run_plan([call])
                self.assertEqual(response["status"], "success")

    def test_growth_rate_sort_and_zero_baseline(self):
        response, _ = self.run_plan([dynamic(comparison="previous", sort_by="payment_amount_sum_change_ratio")])
        rows = response["tables"][0]["rows"]
        self.assertEqual([row["platform_id"] for row in rows], ["PLAT-A", "PLAT-B", "PLAT-Z"])
        self.assertEqual(rows[0]["payment_amount_sum_change_ratio"], 2)
        self.assertEqual(rows[1]["payment_amount_sum_difference"], -150)
        self.assertIsNone(rows[2]["payment_amount_sum_change_ratio"])

    def test_cancel_rank_and_reconciliation(self):
        response, _ = self.run_plan([dynamic(metrics=["cancel_rate", "cancel_count", "net_sales", "cancel_amount_sum"])],
                                    "최근 7일 플랫폼별 취소율이 높은 순위")
        top, second, *_ = response["tables"][0]["rows"]
        self.assertEqual((top["platform_id"], top["cancel_rate"]), ("PLAT-Z", 1))
        self.assertEqual((second["cancel_rate"], second["cancel_count"], second["cancel_amount_sum"], second["net_sales"]),
                         (0.5, 2, 130, 170))
        stats, _ = self.run_plan([tool("get_statistics", CURRENT)], "최근 7일 취소율")
        kpis = {item["label"]: item["value"] for item in stats["kpis"]}
        self.assertEqual(kpis["취소율"], 50)
        self.assertEqual(kpis["취소액"], 140)

    # 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 취소율 순위 오분류를 보정하고 두 후속 도구에 같은 실제 순위 대상을 전달하는지 검증한다.
    def test_wrong_rank_tool_is_repaired_and_binds_two_followups(self):
        anomaly = Mock()
        anomaly.invoke.return_value = {"status": "NO_DATA"}
        response, planner = self.run_plan([tool("detect_anomalies", {**CURRENT, "platform_id": "1"})],
            "최근 7일 취소 비율 1위 플랫폼의 일별 결제 추이와 이상징후를 보여줘.",
            overrides={"detect_anomalies": anomaly})
        self.assertIn("dynamic_analysis", planner.call_args.args[3])
        self.assertEqual([item["tool"] for item in response["metadata"]["tool_statuses"]],
                         ["dynamic_analysis", "get_transaction_trend", "detect_anomalies"])
        self.assertEqual(response["metadata"]["tool_statuses"][1]["arguments"]["platform_id"], "PLAT-Z")
        self.assertEqual(anomaly.invoke.call_args.args[0]["platform_id"], "PLAT-Z")

    # 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 두 독립 분석에 Planner가 같은 기간을 쓰면 각 질문 구간의 명시 기간을 복원하는지 검증한다.
    def test_wrong_independent_dates_are_repaired(self):
        response, _ = self.run_plan([tool("get_statistics", CURRENT), tool("get_transaction_trend", CURRENT)],
                                    "지난주 결제 실적과 최근 7일 일별 결제 추이를 각각 알려줘.")
        periods = [item["arguments"]["start_date"] for item in response["metadata"]["tool_statuses"]]
        self.assertEqual(periods, ["2026-06-01", "2026-06-08"])

    # 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 높은 감소율을 음수 변화율의 오름차순으로 해석하고 감소 대상만 반환하는지 검증한다.
    def test_largest_decline_uses_signed_ratio(self):
        response, _ = self.run_plan([tool("compare_periods", CURRENT)],
            "최근 7일 플랫폼별 승인금액 감소율 상위 2개를 보여줘.")
        rows = response["tables"][0]["rows"]
        self.assertEqual([row["platform_id"] for row in rows], ["PLAT-B"])
        self.assertEqual(rows[0]["payment_amount_sum_change_ratio"], -0.5)

    def test_condition_and_cross_group(self):
        response, _ = self.run_plan([dynamic(
            group_by=["merchant_id", "payment_method"], comparison="previous",
            having=[{"metric": "payment_amount_sum_difference", "operator": "lt", "value": 0}],
        )])
        self.assertEqual(len(response["tables"][0]["rows"]), 1)
        row = response["tables"][0]["rows"][0]
        self.assertEqual((row["platform_id"], row["merchant_id"], row["payment_method"]), ("PLAT-B", "SHOP", "CARD"))

    def test_explicit_period_comparison_and_independent_dates(self):
        dates = "2026.05.20~2026.05.21과 2026년 6월 8일부터 2026년 6월 14일까지"
        legacy = {**CURRENT, "compare_start_date": "2026-05-20", "compare_end_date": "2026-05-21"}
        response, _ = self.run_plan([tool("compare_periods", legacy)], dates + " 결제금액을 비교해줘")
        row = response["tables"][0]["rows"][0]
        self.assertEqual((row["payment_amount_sum"], row["payment_amount_sum_previous"]), (500, 100))
        legacy = {"start_date": "2026-05-20", "end_date": "2026-05-21"}
        response, _ = self.run_plan([tool("compare_periods", legacy)],
                                    "2026-05-20~2026-05-21 대비 2026-06-08~2026-06-14 결제금액을 비교해줘")
        row = response["tables"][0]["rows"][0]
        self.assertEqual((row["payment_amount_sum"], row["payment_amount_sum_previous"]), (500, 100))
        first = {"start_date": "2026-06-01", "end_date": "2026-06-07"}
        response, _ = self.run_plan([tool("get_statistics", first), tool("get_transaction_trend", CURRENT)],
                                    "지난주 통계와 최근 7일 거래 추이")
        self.assertEqual(response["status"], "success")
        self.assertEqual([entry["arguments"]["start_date"] for entry in response["metadata"]["tool_statuses"]],
                         ["2026-06-01", "2026-06-08"])

    def test_legacy_cross_period_and_forecast_horizon(self):
        forecast = Mock()
        forecast.invoke.return_value = {"status": "NO_DATA"}
        response, _ = self.run_plan([dynamic(), tool("forecast_transactions", {"origin_date": "2026-06-07"})],
                                    "최근 7일 결제금액이 가장 많이 감소한 플랫폼의 향후 30일 매출을 예측해줘",
                                    overrides={"forecast_transactions": forecast})
        forecast.invoke.assert_called_once_with({"horizon": 30, "platform_id": "PLAT-B"})
        self.assertEqual(response["status"], "partial")

    # 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 기간 안내가 포함된 순차 분석에서도 기존 Planner에 전달하는 안내 길이를 검증한다.
    def test_rank_feedback_fits_legacy_planner(self):
        source = dynamic(sort_by="payment_amount_sum", limit=1)
        target = tool("detect_anomalies", foreach={"call_index": 0, "group": "platform_id", "limit": 1})
        _, planner = self.run_plan([source, target], "결제금액 상위 플랫폼의 이상징후 분석",
                                   default=CURRENT, overrides={"detect_anomalies": Mock()})
        feedback = planner.call_args.args[3]
        self.assertLessEqual(len(feedback), 300)
        self.assertIn(CURRENT["start_date"], feedback)
        self.assertIn("foreach", feedback)

    def test_dependency_ranking_and_partial_failure(self):
        anomaly = Mock()
        anomaly.invoke.side_effect = [
            {"status": "READY", "data": {"alerts": [], "alert_count": 0, "scored_windows": 3}},
            RuntimeError("synthetic failure"),
        ]
        response, planner = self.run_plan([
            dynamic(metrics=["cancel_rate"], sort_by="cancel_rate", limit=2),
            tool("detect_anomalies", CURRENT, foreach={"call_index": 0, "group": "platform_id", "limit": 2}),
        ], "최근 7일 취소율 상위 2개 플랫폼의 이상징후를 봐줘",
            overrides={"detect_anomalies": anomaly})
        self.assertEqual(response["status"], "partial")
        self.assertEqual([call.args[0]["platform_id"] for call in anomaly.invoke.call_args_list], ["PLAT-Z", "PLAT-A"])
        self.assertEqual(planner.call_count, 1)
        self.assertIn("선행 집계", response["summary"])

    def test_top_platforms_then_payment_clusters(self):
        clusters = Mock()
        clusters.invoke.return_value = {"status": "READY", "data": [{"name": "테스트 군집", "count": 2}]}
        response, _ = self.run_plan([
            dynamic(metrics=["transaction_count"], sort_by="transaction_count"),
            tool("analyze_payment_clusters", CURRENT),
        ], "최근 7일 거래건수 상위 3개 플랫폼의 결제 패턴을 비교해줘",
            overrides={"analyze_payment_clusters": clusters})
        self.assertEqual(response["status"], "success")
        targets = [call.args[0]["platform_id"] for call in clusters.invoke.call_args_list]
        self.assertEqual(targets, ["PLAT-A", "PLAT-B", "PLAT-Z"])

    def test_decreased_platforms_then_anomalies(self):
        anomaly = Mock()
        anomaly.invoke.return_value = {"status": "READY", "data": {"alerts": [], "alert_count": 0, "scored_windows": 3}}
        response, _ = self.run_plan([
            dynamic(), tool("detect_anomalies", CURRENT),
        ], "최근 7일 직전 기간보다 매출이 감소한 플랫폼을 찾아 각각의 이상징후를 확인해줘",
            overrides={"detect_anomalies": anomaly})
        self.assertEqual(response["status"], "success")
        self.assertEqual(anomaly.invoke.call_args.args[0]["platform_id"], "PLAT-B")
        anomaly.invoke.assert_called_once()

    def test_empty_and_out_of_scope(self):
        response, _ = self.run_plan([dynamic(having=[{
            "metric": "payment_amount_sum", "operator": "gte", "value": 10000,
        }])])
        self.assertEqual(response["status"], "no_data")
        response, _ = self.run_plan([tool("get_statistics", {**CURRENT, "platform_id": "PLAT-B"})],
                                    scope=Scope(platform_id="PLAT-A"))
        self.assertEqual(response["status"], "error")
        self.assertEqual(self.facts.call_count, 1)

    def test_unsupported_merchant_forecast(self):
        forecast = Mock()
        response, _ = self.run_plan([
            dynamic(group_by=["merchant_id"], sort_by="payment_amount_sum"),
            tool("forecast_transactions", foreach={"call_index": 0, "group": "merchant_id"}),
        ], overrides={"forecast_transactions": forecast})
        self.assertEqual(response["status"], "clarify")
        forecast.invoke.assert_not_called()

    def test_threshold_from_legacy_plan_and_share_chart(self):
        response, _ = self.run_plan(
            [dynamic()], "최근 7일 플랫폼별 결제금액 150원 이상인 곳을 보여줘", visuals=("pie",),
        )
        rows = response["tables"][0]["rows"]
        self.assertEqual({row["platform_id"] for row in rows}, {"PLAT-A", "PLAT-B"})
        share = response["charts"][-1]
        self.assertEqual((share["type"], share["format"]), ("bar", "percent"))
        self.assertAlmostEqual(sum(point["y"] for point in share["points"]), 1)

    def test_empty_source_skips_target_and_duplicate_invokes_once(self):
        anomaly = Mock()
        response, _ = self.run_plan([
            dynamic(having=[{"metric": "payment_amount_sum", "operator": "gt", "value": 500}]),
            tool("detect_anomalies", CURRENT, foreach={"call_index": 0, "group": "platform_id"}),
        ], overrides={"detect_anomalies": anomaly})
        self.assertEqual(response["status"], "no_data")
        self.assertEqual(response["metadata"]["tool_statuses"][1]["reason"], "NO_REFERENCE_TARGET")
        anomaly.invoke.assert_not_called()

        statistics = tool("get_statistics", CURRENT)
        self.facts.reset_mock()
        response, _ = self.run_plan([statistics, statistics])
        self.assertEqual(response["status"], "success")
        self.facts.assert_called_once()

    def test_budget_and_single_unbound_model(self):
        with patch("analytics.financial_agent.TOOL_BUDGET_SECONDS", 0):
            response, _ = self.run_plan([dynamic()])
        self.assertEqual(response["metadata"]["tool_statuses"][0]["reason"], "EXECUTION_BUDGET")
        self.facts.assert_not_called()
        anomaly = Mock()
        response, planner = self.run_plan(
            [tool("detect_anomalies", CURRENT)], "취소율이 가장 높은 플랫폼의 이상징후를 봐줘",
            overrides={"detect_anomalies": anomaly},
        )
        self.assertEqual(response["status"], "error")
        self.assertEqual(planner.call_count, 2)
        anomaly.invoke.assert_not_called()

    def test_ambiguous_industry_alias_requests_code(self):
        guard = build_entity_guard(pd.DataFrame(ENTITIES), {"IND-A": "같은 업종", "IND-B": "같은 업종"})
        self.assertIn("업종 코드", guard[0]("같은 업종의 거래 통계"))

    def test_default_and_api_shape(self):
        app = FastAPI()
        app.include_router(financial_chat.router)
        app.dependency_overrides[access_scope] = Scope
        client = TestClient(app)
        reading = (date.fromisoformat(AS_OF), ENTITIES, {}, Period.model_validate(CURRENT))
        planner = Mock(return_value={"action": "analyze", "tool_calls": [tool("get_statistics")]})
        with patch.object(financial_chat, "observation", return_value=reading), \
                patch.object(financial_chat, "RemotePlanner", return_value=planner), \
                patch.dict("os.environ", {"ANALYTICS_PLANNER_KEY": "mock-test-placeholder"}):
            result = client.post("/api/analytics/chat", json={"question": "기본 통계"})
        self.assertEqual(result.status_code, 200, result.text)
        payload = result.json()
        self.assertEqual(set(payload), {"status", "summary", "kpis", "charts", "tables", "insights", "metadata"})
        self.assertEqual(payload["status"], "success")
        self.assertEqual(result.headers["Cache-Control"], "private, no-store")
        self.assertEqual(payload["metadata"]["tool_statuses"][0]["arguments"], CURRENT)
        json.dumps(payload, allow_nan=False)
