# 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 금융 채팅의 질문 내 조건 선별과 대화 간 대상 참조 및 인가를 검증한다.
from datetime import date
import unittest
from unittest.mock import Mock, patch
from contextlib import ExitStack

from fastapi import FastAPI
from fastapi.testclient import TestClient

from analytics.api import financial_chat
from analytics.api.reports import Period
from analytics.financial_context import planner_industry_map
from test_financial_agent import AS_OF, CURRENT, ENTITIES, payments, tool


OLD_PERIOD = {"start_date": "2026-06-01", "end_date": "2026-06-07"}


def plan(*calls):
    return {"action": "analyze", "tool_calls": list(calls)}


class FinancialChatContextTests(unittest.TestCase):
    def setUp(self):
        self.stack = self.enterContext(ExitStack())
        app = FastAPI()
        app.include_router(financial_chat.router)
        self.client = self.stack.enter_context(TestClient(app))
        self.stack.enter_context(patch.dict("os.environ", {
            "ANALYTICS_INTERNAL_KEY": "mock-internal-key",
            "ANALYTICS_PLANNER_KEY": "mock-planner-key",
        }))
        self.observation = self.stack.enter_context(patch.object(financial_chat, "observation", return_value=(
            date.fromisoformat(AS_OF), ENTITIES,
            {"IND-A": "테스트업종A", "IND-B": "테스트업종B"},
            Period.model_validate(CURRENT),
        )))
        self.planner = Mock()
        self.stack.enter_context(patch.object(financial_chat, "RemotePlanner", return_value=self.planner))
        self.facts = self.stack.enter_context(patch("analytics.financial_tools.facts", return_value=(payments(), None)))

    def ask(self, question, *, token=None, user="user-a", role="BANK_OPERATOR", platform=None):
        headers = {"X-Analytics-Key": "mock-internal-key", "X-Analytics-Role": role}
        if user is not None:
            headers["X-Analytics-User"] = user
        if platform:
            headers["X-Analytics-Platform"] = platform
        payload = {"question": question}
        if token is not None:
            payload["context_token"] = token
        return self.client.post("/api/analytics/chat", json=payload, headers=headers)

    def first(self, platform="PLAT-A"):
        self.planner.return_value = plan(tool("get_statistics", {**OLD_PERIOD, "platform_id": platform}))
        reply = self.ask(f"2026-06-01~2026-06-07 플랫폼 코드 {platform} 기본 통계")
        self.assertEqual(reply.json()["status"], "success", reply.text)
        return reply.json()["metadata"]["context_token"]

    def test_subject_and_period_are_inherited_and_can_be_changed_independently(self):
        token = self.first()
        self.planner.return_value = plan(tool("get_statistics"))
        same = self.ask("그 플랫폼의 취소율도 알려줘.", token=token)
        self.assertEqual(same.json()["status"], "success", same.text)
        self.assertEqual(same.json()["metadata"]["tool_statuses"][0]["arguments"], {**OLD_PERIOD, "platform_id": "PLAT-A"})
        self.assertIn("PLAT-A", self.planner.call_args.args[3])

        fresh_dates = self.ask("그 플랫폼의 최근 7일 통계를 알려줘.", token=token)
        self.assertEqual(fresh_dates.json()["metadata"]["tool_statuses"][0]["arguments"], {**CURRENT, "platform_id": "PLAT-A"})
        self.planner.return_value = plan(tool("get_statistics", {"platform_id": "PLAT-B"}))
        fresh_target = self.ask("같은 기간 플랫폼 코드 PLAT-B 통계도 알려줘.", token=token)
        self.assertEqual(fresh_target.json()["metadata"]["tool_statuses"][0]["arguments"], {**OLD_PERIOD, "platform_id": "PLAT-B"})
        self.planner.return_value = plan(tool("get_statistics"))
        whole = self.ask("그럼 전체 결제 통계도 알려줘.", token=token)
        self.assertEqual(whole.json()["metadata"]["tool_statuses"][0]["arguments"], OLD_PERIOD)

    def test_rank_is_resolved_from_the_returned_rows(self):
        self.planner.return_value = plan(tool("dynamic_analysis", {
            "filters": CURRENT, "group_by": ["platform_id"], "metrics": ["payment_amount_sum"],
            "sort_by": "payment_amount_sum", "limit": 3,
        }))
        first = self.ask("최근 7일 플랫폼별 결제금액 상위 3개를 알려줘.")
        initial = first.json()
        self.assertEqual(initial["status"], "success", first.text)
        ranked = initial["tables"][0]["rows"]
        token = initial["metadata"]["context_token"]
        self.planner.return_value = plan(tool("get_statistics"))
        second = self.ask("그중 두 번째의 통계를 보여줘.", token=token).json()
        self.assertEqual(second["metadata"]["tool_statuses"][0]["arguments"],
                         {**CURRENT, "platform_id": ranked[1]["platform_id"]})
        ambiguous = self.ask("그중 어떤 곳의 통계를 다시 알려줘.", token=second["metadata"]["context_token"])
        self.assertEqual(ambiguous.json()["status"], "clarify")

    # 담당자: 최윤하 | 날짜: 2026-12-08 | 기능: 이전 문맥과 Planner 확인 요청보다 현재 질문의 복수 조건으로 후속 대상을 확정하는지 검증한다.
    def test_inline_selection_uses_both_conditions_with_or_without_context(self):
        token = self.first("PLAT-B")
        frame = payments()
        frame.loc[frame["transaction_key"].eq("1"), "payment_amount"] = 500
        self.facts.return_value = (frame, None)
        self.planner.return_value = {"action": "clarify", "message": "플랫폼 코드가 필요합니다.",
                                     "visualizations": ["table"]}
        anomalies = Mock()
        anomalies.return_value.model_dump.return_value = {
            "status": "READY", "data": {"alerts": [{"date": "2026-06-10", "family": "cancel"}],
                                        "alert_count": 1, "scored_windows": 2},
        }
        question = "최근 7일간 직전 기간보다 승인액이 줄고 취소율이 증가한 플랫폼을 찾아서 해당 플랫폼의 이상징후를 봐줘."
        with patch("analytics.report_models.get_anomaly_report", anomalies):
            for context in (None, token):
                with self.subTest(with_context=bool(context)):
                    result = self.ask(question, token=context).json()
                    self.assertEqual(result["status"], "success", result)
                    source, follow = result["metadata"]["tool_statuses"]
                    self.assertEqual([condition["metric"] for condition in source["arguments"]["having"]],
                                     ["payment_amount_sum_difference", "cancel_rate_difference"])
                    self.assertEqual(follow["arguments"]["platform_id"], "PLAT-A")
                    self.assertIn("플랫폼 PLAT-A", result["summary"])
                    self.assertTrue(result["charts"])

    def test_conversations_and_users_are_isolated(self):
        thread_a = self.first("PLAT-A")
        thread_b = self.first("PLAT-B")
        self.planner.return_value = plan(tool("get_statistics"))
        for token, target in ((thread_a, "PLAT-A"), (thread_b, "PLAT-B")):
            reply = self.ask("그 플랫폼의 통계를 알려줘.", token=token)
            self.assertEqual(reply.json()["metadata"]["tool_statuses"][0]["arguments"]["platform_id"], target)
        self.planner.reset_mock()
        for kwargs in ({"user": "user-b"}, {"role": "BANK_APPROVER"},
                       {"role": "PLATFORM", "platform": "PLAT-A"}):
            response = self.ask("그 플랫폼은 어때?", token=thread_a, **kwargs)
            self.assertEqual(response.status_code, 409)
        self.planner.assert_not_called()

    def test_revoked_target_tampered_and_expired_context_are_rejected(self):
        token = self.first()
        self.observation.return_value = (
            date.fromisoformat(AS_OF), [ENTITIES[1]], {"IND-B": "테스트업종B"}, Period.model_validate(CURRENT),
        )
        self.planner.reset_mock()
        self.facts.reset_mock()
        self.assertEqual(self.ask("그 플랫폼의 통계", token=token).json()["status"], "clarify")
        self.assertEqual(self.ask("그 플랫폼의 통계", token="x" + token[1:]).status_code, 409)
        self.assertEqual(self.ask("그 플랫폼의 통계", token=token, user=None).status_code, 400)
        with patch("analytics.financial_context.time", return_value=4_000_000_000):
            self.assertEqual(self.ask("그 플랫폼의 통계", token=token).status_code, 409)
        self.planner.assert_not_called()
        self.facts.assert_not_called()

    def test_legacy_requests_and_training_map(self):
        self.planner.return_value = plan(tool("get_statistics", {"industry": "테스트업종A"}))
        reply = self.ask("테스트업종A 기본 통계", user=None)
        self.assertEqual(reply.json()["status"], "success", reply.text)
        self.assertEqual(self.planner.call_args.args[2], {"테스트업종A": "IND-A", "테스트업종B": "IND-B"})
        meta = reply.json()["metadata"]
        self.assertNotIn("context_token", meta)
        self.assertEqual(meta["tool_statuses"][0]["arguments"]["industry"], "IND-A")
        self.assertEqual(planner_industry_map({"A": "중복", "B": "중복", "C": "고유"}),
                         {"A": "A", "B": "B", "고유": "C"})
