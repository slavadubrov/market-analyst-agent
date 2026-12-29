"""What a person decides, and what the program must not do after that decision.

The graphs, the checkpoints and the ledger are real. The research nodes return
fixed values, so no test needs a model, a database or the network.
"""

from functools import partial

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from market_analyst import app, cli
from market_analyst.memory.document import DocumentMemory
from market_analyst.runtime.evaluator import EvaluatorVerdict
from market_analyst.runtime.failures import RunRefused
from market_analyst.runtime.idempotency import get_idempotency_store
from market_analyst.schemas import DraftReport, ExecutionMode, PlanStep, UserProfile
from market_analyst.workflows import analysis_workflow, combined_workflow
from market_analyst.workflows.analysis_workflow import run_analysis
from market_analyst.workflows.combined_workflow import approve_combined_report, approve_combined_trade, create_combined_graph, run_combined_analysis
from market_analyst.workflows.trade_workflow import approve_trade, create_trade_graph, run_trade


def research_nodes(verdict="pass", recommendation="buy"):
    draft = DraftReport(ticker="NVDA", title="T", summary="S", analysis="A", recommendation=recommendation, confidence=0.7, risk_factors=["R"])
    return {
        "planner": lambda state: {"plan": [PlanStep(step_number=1, description="Price")]},
        "executor": lambda state: {"current_step_index": 1},
        "reporter": lambda state: {"draft_report": draft},
        "evaluator": lambda state: {"evaluator_verdict": verdict, "evaluator_reasons": ["The price has no source"] if verdict == "fail" else []},
    }


@pytest.fixture
def start_combined(monkeypatch, tmp_path):
    """Start a combined run with fixed research, up to the first approval."""
    monkeypatch.setattr(combined_workflow, "load_user_profile", lambda _: UserProfile())
    monkeypatch.setattr(analysis_workflow, "get_document_memory", lambda: DocumentMemory(tmp_path))

    def start(saver, *, query="Analyze NVDA", **nodes):
        monkeypatch.setattr(combined_workflow, "create_combined_graph", partial(create_combined_graph, nodes=research_nodes(**nodes)))
        return run_combined_analysis(query, thread_id="combined", checkpointer=saver, force_mode=ExecutionMode.DEEP_RESEARCH, trade_amount=5000)

    return start


@pytest.mark.parametrize("workflow", ["trade", "combined"])
def test_rejected_trade_never_runs(workflow, start_combined):
    saver = InMemorySaver()
    if workflow == "trade":
        thread_id = run_trade("buy", "NVDA", 5000, "test", checkpointer=saver)["thread_id"]
        reject, graph = approve_trade, create_trade_graph(checkpointer=saver)
    else:
        thread_id = start_combined(saver)["thread_id"]
        assert approve_combined_report(thread_id, saver)["requires_trade_approval"]
        reject, graph = approve_combined_trade, create_combined_graph(checkpointer=saver)

    assert reject(thread_id, saver, approve=False) == {"thread_id": thread_id, "executed": False, "rejected": True}

    for decide in (approve_trade, approve_combined_trade):
        with pytest.raises(ValueError, match="not awaiting"):
            decide(thread_id, saver, approve=True)
    state = graph.get_state({"configurable": {"thread_id": thread_id}})
    assert state.next == ()
    assert state.values["error"] == "Rejected by reviewer"
    assert not state.values.get("trade_executed")
    assert not get_idempotency_store().has(thread_id, "approved-trade")


def test_combined_run_with_a_rejected_draft_offers_no_approval(start_combined, capsys):
    saver = InMemorySaver()
    result = start_combined(saver, verdict="fail")

    assert result["needs_revision"]
    assert not result["requires_report_approval"]
    with pytest.raises(ValueError, match="not passed evaluation"):
        approve_combined_report("combined", saver)

    cli._print_combined_result(result, "combined")
    printed = capsys.readouterr().out
    assert "The price has no source" in printed
    assert "--approve" not in printed
    status, _, _, report_approval, _, trade_approval = app._handle_combined_result(result, "", "combined")
    assert "The price has no source" in status
    assert not report_approval["visible"] and not trade_approval["visible"]


def test_second_combined_run_on_the_same_thread_is_refused(start_combined):
    saver = InMemorySaver()
    start_combined(saver, recommendation="buy")

    with pytest.raises(RunRefused, match="already exists"):
        start_combined(saver, query="Analyze AMD", recommendation="sell")

    saved = create_combined_graph(checkpointer=saver).get_state({"configurable": {"thread_id": "combined"}})
    assert saved.values["messages"][0].content == "Analyze NVDA"
    assert saved.values["draft_report"].recommendation == "buy"


def test_resume_does_not_approve_the_trade_it_waits_for(start_combined):
    saver = InMemorySaver()
    start_combined(saver)
    approve_combined_report("combined", saver)

    resumed = run_combined_analysis("Analyze NVDA", thread_id="combined", checkpointer=saver, retry_delivery=True)

    assert resumed["requires_trade_approval"]
    assert not resumed["trade_executed"]
    assert not get_idempotency_store().has("combined", "approved-trade")


def test_second_trade_on_the_same_thread_is_refused():
    saver = InMemorySaver()
    thread_id = run_trade("buy", "NVDA", 5000, "test", checkpointer=saver)["thread_id"]

    with pytest.raises(RunRefused):
        run_trade("sell", "AMD", 100, "test", thread_id=thread_id, checkpointer=saver)


@pytest.fixture
def saved_analysis(monkeypatch, tmp_path):
    """A finished analysis that waits for the approval of its report. Returns the report archive."""
    saver, archive = InMemorySaver(), DocumentMemory(tmp_path)
    monkeypatch.setattr(analysis_workflow, "create_graph", partial(analysis_workflow.create_graph, nodes=research_nodes()))
    monkeypatch.setattr(analysis_workflow, "load_user_profile", lambda _: UserProfile())
    monkeypatch.setattr(analysis_workflow, "get_document_memory", lambda: archive)
    for module in (app, cli):
        monkeypatch.setattr(module, "get_checkpointer", lambda: saver)
    run_analysis("Analyze NVDA", thread_id="saved", checkpointer=saver, force_mode=ExecutionMode.DEEP_RESEARCH)
    return archive


def test_edit_option_changes_the_published_recommendation(saved_analysis, monkeypatch):
    checked = []

    def evaluate(report, **_):
        checked.append(report.recommendation)
        return EvaluatorVerdict(verdict="pass", reasons=[])

    monkeypatch.setattr("market_analyst.runtime.evaluator.evaluate_draft_report", evaluate)
    monkeypatch.setattr("sys.argv", ["market-analyst", "--approve", "--thread-id", "saved", "--edit-recommendation", "hold"])

    cli.main()

    assert checked == ["hold"]
    [report] = saved_analysis.list_docs(namespace="research")
    assert "**Recommendation:** HOLD" in saved_analysis.read_doc(namespace="research", key=report["key"])["content"]


def test_ui_continues_a_saved_run_with_its_own_question(saved_analysis):
    report, status, thread_id, approval = app.run_analysis_ui("Another question", "default", "haiku", "auto", "saved")

    assert "Resumed: Analyze NVDA" in status
    assert "PAUSED" in status
    assert "NVDA" in report
    assert thread_id == "saved"
    assert approval["visible"]
