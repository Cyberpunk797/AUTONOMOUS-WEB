"""Bounded demo orchestration: plan, retrieve, build, execute tests, review and repair.

Repairs are stored fixtures. User-supplied source and Ollama generation run
through the separate review_code workflow; this workflow does not generate arbitrary applications.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, TypedDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.agent.tools import (
    compile_and_test_c_module,
    run_c_tests,
    list_workspace_files,
    write_workspace_file,
)
from ai.defect.infer.predict import predict as codebert_predict
from ai.rag.retriever import CodeRAGRetriever, retrieve_context

from ai.agent.graph_runtime import END, StateGraph, BACKEND as _GRAPH_BACKEND
from ai.agent.progress import track_node


# ============================================================================
# 1. Explicit TypedDict State Schema (Section 3 & 4 of AutonomousWeb.pdf)
# ============================================================================
class AgentState(TypedDict):
    detector_mode: str
    task_key: str
    objective: str
    subtasks: List[str]
    rag_context: List[Dict[str, Any]]
    target_filename: str
    test_filename: str
    code: str
    test_code: str
    syntax_check: Dict[str, Any]
    test_result: Dict[str, Any]
    dl_verification: Dict[str, Any]
    iteration: int
    max_iterations: int
    execution_trace: List[str]
    history: List[Dict[str, Any]]
    repair_source: str
    workspace_files: List[str]
    status: str


# ============================================================================
# 2. Built-in Bounded Task Scenarios for Reproducible Lab Evaluation
# ============================================================================
from ai.agent.scenarios import TASK_SCENARIOS


def _resolve_scenario(task_key: str, objective: str) -> Dict[str, str]:
    if task_key in TASK_SCENARIOS:
        return TASK_SCENARIOS[task_key]
    obj_lower = objective.lower()
    if "packet" in obj_lower or "malloc" in obj_lower or "realloc" in obj_lower:
        return TASK_SCENARIOS["packet_alloc"]
    if "device" in obj_lower or "null" in obj_lower or "pointer" in obj_lower:
        return TASK_SCENARIOS["device_session"]
    raise ValueError(f"Unsupported task: {task_key!r}. Choose a built-in scenario.")


# ============================================================================
# 3. Graph Nodes (Plan -> Retrieve -> Build -> Verify -> Refine -> Deliver)
# ============================================================================
def planner_node(state: AgentState) -> Dict[str, Any]:
    """Stage 1 & 3 (Understand & Plan): Decompose high-level objective into subtasks."""
    scenario = _resolve_scenario(state.get("task_key", "auth_query"), state["objective"])
    target_file = scenario["target_filename"]
    test_file = scenario["test_filename"]

    subtasks = [
        f"1. [Understand] Parse objective and security constraints for `{target_file}`.",
        "2. [Research / M2 RAG] Retrieve top-k secure coding rules from local vector store.",
        f"3. [Build / M3 Tools] Generate initial prototype `{target_file}` and test suite `{test_file}` in isolated `workspace/`.",
        "4. [Test & Verify / M1 DL] Run GCC/AST syntax check, unit tests, and CodeBERT+LoRA defect verification.",
        "5. [Analyse & Refine / M4 Loop] If CodeBERT flags a vulnerability, inject RAG secure pattern to repair and re-verify.",
    ]
    trace = list(state.get("execution_trace", [])) + ["plan"]
    return {
        "subtasks": subtasks,
        "target_filename": target_file,
        "test_filename": test_file,
        "iteration": 1,
        "execution_trace": trace,
        "history": [],
    }


def retriever_node(state: AgentState) -> Dict[str, Any]:
    """Stage 2 (Research / M2 Knowledge Layer): Semantic retrieval over local knowledge base."""
    docs = (CodeRAGRetriever(use_neural=False, security_only=True).retrieve(state["objective"], top_k=2)
            if state.get("detector_mode") == "rules"
            else retrieve_context(state["objective"], top_k=2))
    trace = list(state["execution_trace"]) + ["retrieve"]
    return {
        "rag_context": docs,
        "execution_trace": trace,
    }


def builder_node(state: AgentState) -> Dict[str, Any]:
    """Stage 4 (Build / M3 Workspace Tools): Write initial code & unit test to isolated workspace."""
    scenario = _resolve_scenario(state.get("task_key", "auth_query"), state["objective"])
    initial_code = scenario["initial_vulnerable_code"]
    test_code = scenario["c_test"]

    write_workspace_file(state["target_filename"], initial_code)
    write_workspace_file(state["test_filename"], test_code)

    trace = list(state["execution_trace"]) + ["build"]
    return {
        "code": initial_code,
        "test_code": test_code,
        "execution_trace": trace,
    }


def verify_node(state: AgentState) -> Dict[str, Any]:
    """Stage 5 & 6a (Test & DL Verify): Execute unit tests + CodeBERT+LoRA vulnerability model."""
    syntax_res = compile_and_test_c_module(state["target_filename"])
    test_res = run_c_tests(state["target_filename"], state["test_code"])
    dl_res = codebert_predict(state["code"], mode=state.get("detector_mode", "hybrid"))

    iteration_record = {
        "iteration": state["iteration"],
        "stage": "initial_build" if state["iteration"] == 1 else "self_repaired_build",
        "code": state["code"],
        "syntax_valid": syntax_res["syntax_valid"],
        "compiler_used": syntax_res["compiler"],
        "functional_test_passed": test_res["passed"],
        "functional_stdout": test_res["stdout"],
        "dl_label": dl_res["label"],
        "dl_class": dl_res["class"],
        "defect_probability": dl_res["defect_probability"],
        "clean_probability": dl_res["clean_probability"],
        "detector_engine": dl_res["engine"],
        "model_available": dl_res["model_available"],
        "fallback_reason": dl_res["fallback_reason"],
        "findings": dl_res["findings"],
        "functional_stderr": test_res["stderr"],
        "repair_source": state.get("repair_source", "initial_fixture"),
        "action_taken": (
            "CHECKS_REQUIRE_ATTENTION (Inspect detector, compiler and test evidence)"
            if dl_res["label"] == "defect" or not test_res["passed"] or not syntax_res["syntax_valid"]
            else "CHECKS_PASSED (Review detector evidence before delivery)"
        ),
    }

    trace = list(state["execution_trace"]) + [f"verify(iter={state['iteration']}:{dl_res['label']})"]
    new_history = list(state["history"]) + [iteration_record]

    return {
        "syntax_check": syntax_res,
        "test_result": test_res,
        "dl_verification": dl_res,
        "history": new_history,
        "execution_trace": trace,
    }


def refiner_node(state: AgentState) -> Dict[str, Any]:
    """Apply the stored teaching repair. Generated repairs use repair.py instead."""
    scenario = _resolve_scenario(state.get("task_key", "auth_query"), state["objective"])
    repaired_code = scenario["repaired_secure_code"]

    write_workspace_file(state["target_filename"], repaired_code)
    trace = list(state["execution_trace"]) + ["refine(stored_demo_fixture)"]

    return {
        "code": repaired_code,
        "iteration": state["iteration"] + 1,
        "repair_source": "stored_demo_fixture",
        "execution_trace": trace,
    }


def deliver_node(state: AgentState) -> Dict[str, Any]:
    """Stage 7 (Deliver): Finalize verified prototype artifacts and workspace inventory."""
    is_clean = state["dl_verification"].get("label") == "clean"
    tests_ok = state["test_result"].get("passed", False)
    syntax_ok = state["syntax_check"].get("syntax_valid", False)

    if is_clean and tests_ok and syntax_ok:
        status = "DELIVERED_VERIFIED"
    elif tests_ok and syntax_ok and state["dl_verification"].get("label") == "unknown" and not state["dl_verification"].get("findings"):
        status = "CHECKS_PASSED_REVIEW_REQUIRED"
    else:
        status = "DELIVERED_WITH_WARNINGS"
    trace = list(state["execution_trace"]) + ["deliver"]

    return {
        "status": status,
        "workspace_files": list_workspace_files(),
        "execution_trace": trace,
    }


# ============================================================================
# 4. Conditional Router
# ============================================================================
def route_after_verification(state: AgentState) -> str:
    """Conditional edge deciding whether to deliver or loop back to the Refiner."""
    is_clean = state["dl_verification"].get("label") == "clean"
    tests_ok = state["test_result"].get("passed", False)
    syntax_ok = state["syntax_check"].get("syntax_valid", False)

    rule_review_only = (
        not state["dl_verification"].get("model_available")
        and not state["dl_verification"].get("findings")
    )
    if tests_ok and syntax_ok and (is_clean or rule_review_only):
        return "deliver"
    # Reapplying the same stored repair cannot resolve a remaining model disagreement.
    if state.get("repair_source") == "stored_demo_fixture" and state["iteration"] > 1:
        return "deliver"
    if state["iteration"] >= state.get("max_iterations", 3):
        return "deliver"
    return "refine"


def build_autonomous_graph(progress=None):
    """Compile and return the Stateful LangGraph Workflow."""
    workflow = StateGraph(AgentState)

    workflow.add_node("plan", track_node("plan", planner_node, progress))
    workflow.add_node("retrieve", track_node("retrieve", retriever_node, progress))
    workflow.add_node("build", track_node("build", builder_node, progress))
    workflow.add_node("verify", track_node("verify", verify_node, progress))
    workflow.add_node("refine", track_node("refine", refiner_node, progress))
    workflow.add_node("deliver", track_node("deliver", deliver_node, progress))

    workflow.set_entry_point("plan")
    workflow.add_edge("plan", "retrieve")
    workflow.add_edge("retrieve", "build")
    workflow.add_edge("build", "verify")

    workflow.add_conditional_edges(
        "verify",
        route_after_verification,
        {
            "refine": "refine",
            "deliver": "deliver",
        },
    )
    workflow.add_edge("refine", "verify")
    workflow.add_edge("deliver", END)

    return workflow.compile()


def run_autonomous_task(
    task_key: str = "auth_query",
    custom_objective: str = "",
    max_iterations: int = 3,
    detector_mode: str = "hybrid",
    progress=None,
) -> Dict[str, Any]:
    """Execute a complete end-to-end autonomous task through the LangGraph state machine."""
    if detector_mode not in {"rules", "hybrid", "neural"}:
        raise ValueError("Unknown detector mode")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least one")
    scenario = _resolve_scenario(task_key, custom_objective)
    objective = custom_objective or scenario["objective"]

    app = build_autonomous_graph(progress)
    initial_state: AgentState = {
        "detector_mode": detector_mode,
        "task_key": task_key,
        "objective": objective,
        "subtasks": [],
        "rag_context": [],
        "target_filename": scenario["target_filename"],
        "test_filename": scenario["test_filename"],
        "code": "",
        "test_code": "",
        "syntax_check": {},
        "test_result": {},
        "dl_verification": {},
        "iteration": 1,
        "max_iterations": max_iterations,
        "execution_trace": [],
        "history": [],
        "workspace_files": [],
        "status": "INITIALIZED",
    }
    final_state = app.invoke(initial_state)
    final_state["orchestrator_backend"] = _GRAPH_BACKEND
    return final_state


def main():
    parser = argparse.ArgumentParser(description="Milestone 4: Run LangGraph Autonomous Orchestrator.")
    parser.add_argument(
        "--task",
        type=str,
        default="auth_query",
        choices=list(TASK_SCENARIOS.keys()),
        help="Task scenario to execute",
    )
    args = parser.parse_args()

    result = run_autonomous_task(task_key=args.task)
    print(
        json.dumps(
            {
                "task_key": result["task_key"],
                "status": result["status"],
                "iterations": len(result["history"]),
                "execution_trace": " -> ".join(result["execution_trace"]),
                "history": result["history"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
