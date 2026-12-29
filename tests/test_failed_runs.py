"""What happens to a queued run when one step fails: try again, or end at once.

The worker, the graph and the nodes under test are real. The queue, the models
and the market data are replaced, so no test needs Redis, a key or the network.
"""

from dataclasses import replace
from functools import partial

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from market_analyst.llm import ModelSettings
from market_analyst.nodes.executor import executor_node
from market_analyst.nodes.planner import planner_node
from market_analyst.nodes.reporter import reporter_node
from market_analyst.nodes.rewoo_planner import rewoo_planner_node
from market_analyst.nodes.rewoo_solver import rewoo_solver_node
from market_analyst.runtime import worker
from market_analyst.runtime.failures import StepFailed
from market_analyst.runtime.queue import RunJob
from market_analyst.schemas import AgentState, DraftReport, PlanStep, ReWOOPlanStep, UserProfile
from market_analyst.workflows import analysis_workflow

JOB = RunJob(message_id="1-0", thread_id="queued-run", user_id="alice", query="Analyze NVDA", mode="flash")


def draft(_state=None):
    report = DraftReport(ticker="NVDA", title="T", summary="S", analysis="A", recommendation="buy", confidence=0.7, risk_factors=["R"])
    return {"draft_report": report}


class Queue:
    """Delivers one job until the worker acknowledges it or gives it up, as Redis does."""

    def __init__(self, monkeypatch, job, nodes):
        self.job, self.deliveries, self.acknowledged, self.dead = job, 0, False, None
        self.saver = InMemorySaver()
        for name, replacement in {
            "_install_signal_handlers": lambda: None,
            "ensure_consumer_group": lambda: None,
            "get_checkpointer": lambda: self.saver,
            "pull_one": self.pull_one,
            "ack": self.ack,
            "dead_letter": self.dead_letter,
            "_shutdown_requested": False,
        }.items():
            monkeypatch.setattr(worker, name, replacement)
        nodes = {"evaluator": lambda state: {"evaluator_verdict": "pass"}, **nodes}
        monkeypatch.setattr(analysis_workflow, "create_graph", partial(analysis_workflow.create_graph, nodes=nodes))
        monkeypatch.setattr(analysis_workflow, "load_user_profile", lambda _: UserProfile())

    def pull_one(self, **_):
        if self.acknowledged or self.dead:
            worker._shutdown_requested = True
            return None
        assert self.deliveries < 10, "the worker never settles this job"
        self.deliveries += 1
        return replace(self.job, deliveries=self.deliveries)

    def ack(self, _message_id):
        self.acknowledged = True

    def dead_letter(self, _message_id, _payload, error):
        self.dead = error

    def saved(self):
        return analysis_workflow.create_graph(checkpointer=self.saver).get_state({"configurable": {"thread_id": self.job.thread_id}})


def flash_nodes(calls, *steps):
    """The flash route with a fixed plan, the real tool node and a fixed report."""

    def plan(_state):
        calls.append("plan")
        return {"rewoo_plan": list(steps)}

    return {"rewoo_planner": plan, "rewoo_solver": draft}


def snapshot_step(step_id="#E1", tool="get_stock_snapshot", **tool_args):
    return ReWOOPlanStep(step_id=step_id, description="Price", tool_name=tool, tool_args=tool_args or {"ticker": "NVDA"})


@pytest.fixture
def yahoo(monkeypatch):
    """A market data source that raises the listed errors first and answers afterwards."""

    class Yahoo:
        def __init__(self):
            self.errors, self.requests = [], []

        def __call__(self, ticker):
            self.requests.append(ticker)
            if self.errors:
                raise self.errors.pop(0)
            return self

        info = {"regularMarketChangePercent": 2.5, "regularMarketVolume": 50_000_000, "marketCap": 2.5e12, "trailingPE": 25.5}
        fast_info = {"lastPrice": 155.0}

    source = Yahoo()
    monkeypatch.setattr("market_analyst.tools.stock.yf.Ticker", source)
    return source


def test_tool_that_fails_once_is_called_again_by_the_next_delivery(monkeypatch, yahoo):
    calls = []
    yahoo.errors = [RuntimeError("Yahoo answered 500")]
    queue = Queue(monkeypatch, JOB, flash_nodes(calls, snapshot_step()))

    worker.run_forever("worker-1")

    assert (queue.deliveries, queue.acknowledged, queue.dead) == (2, True, None)
    assert yahoo.requests == ["NVDA", "NVDA"]
    assert calls == ["plan"]  # the saved plan is used again, without a second model call
    assert queue.saved().next == ("publish",)


def test_model_call_that_fails_once_repeats_only_its_own_step(monkeypatch):
    class Model(FakeListChatModel):
        calls: int = 0

        def bind_tools(self, tools, **kwargs):
            return self

        def _call(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 2:
                raise TimeoutError("The model did not answer")
            return super()._call(*args, **kwargs)

    model = Model(responses=["Finding of step 1", "Finding of step 2"])
    monkeypatch.setattr("market_analyst.nodes.executor.get_chat_model", lambda **_: model)
    plan = [PlanStep(step_number=1, description="Price"), PlanStep(step_number=2, description="News")]
    queue = Queue(monkeypatch, replace(JOB, mode="deep"), {"planner": lambda state: {"plan": plan}, "reporter": draft})

    worker.run_forever("worker-1")

    assert (queue.deliveries, queue.acknowledged, queue.dead) == (2, True, None)
    assert model.calls == 3  # step 1, the failed call of step 2, step 2 again
    assert [step.result for step in queue.saved().values["plan"]] == ["Finding of step 1", "Finding of step 2"]


def test_failure_that_stays_goes_to_the_dead_letter_stream_after_three_deliveries(monkeypatch, yahoo):
    yahoo.errors = [RuntimeError("Yahoo answered 500")] * 5
    queue = Queue(monkeypatch, JOB, flash_nodes([], snapshot_step()))

    worker.run_forever("worker-1")

    assert (queue.deliveries, queue.acknowledged) == (3, False)
    assert "get_stock_snapshot" in queue.dead and "Yahoo answered 500" in queue.dead
    assert queue.saved().next == ("rewoo_worker",)  # an operator can still resume the run at this step


@pytest.mark.parametrize(
    ("steps", "reason"),
    [
        ([snapshot_step(tool="get_weather")], "get_weather"),
        ([snapshot_step(ticker="Apple Inc")], "Invalid ticker format: APPLE INC"),
        ([snapshot_step(), snapshot_step()], "unique step IDs"),
        ([snapshot_step(tool="execute_python_analysis", code="import os")], "only math, json, and statistics imports"),
    ],
    ids=["unknown tool", "wrong argument", "invalid plan", "blocked code"],
)
def test_failure_that_cannot_get_better_ends_the_run_at_once(monkeypatch, yahoo, steps, reason):
    calls = []
    queue = Queue(monkeypatch, JOB, flash_nodes(calls, *steps))

    worker.run_forever("worker-1")

    assert (queue.deliveries, queue.acknowledged) == (1, False)
    assert reason in queue.dead
    assert (calls, yahoo.requests) == (["plan"], [])
    assert queue.saved().next == ()


def test_job_that_does_not_fit_the_saved_run_is_refused_at_once(monkeypatch, yahoo):
    queue = Queue(monkeypatch, JOB, flash_nodes([], snapshot_step()))
    worker.run_forever("worker-1")
    assert queue.acknowledged

    monkeypatch.setattr(worker, "_shutdown_requested", False)
    queue.job, queue.deliveries, queue.acknowledged = replace(JOB, user_id="bob"), 0, False
    worker.run_forever("worker-1")

    assert (queue.deliveries, queue.acknowledged) == (1, False)
    assert "different principal" in queue.dead
    assert queue.saved().next == ("publish",)  # the run of the first user still waits for its approval


@pytest.mark.parametrize("node", [planner_node, executor_node, reporter_node, rewoo_planner_node, rewoo_solver_node])
def test_every_model_step_can_be_tried_again(node, monkeypatch):
    state = AgentState(
        messages=[HumanMessage(content="Analyze NVDA")],
        plan=[PlanStep(step_number=1, description="Price")],
        rewoo_plan=[snapshot_step().model_copy(update={"result": "155"})],
        model_settings=ModelSettings(provider="openai", model="fixture").model_dump(),
    )
    monkeypatch.delenv("OPENAI_API_KEY")

    with pytest.raises(StepFailed, match="Set OPENAI_API_KEY"):
        node(state)
