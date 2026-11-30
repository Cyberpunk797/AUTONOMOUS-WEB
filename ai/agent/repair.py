"""Review user-supplied C code and optionally request a local Ollama repair.

Unlike the teaching graph, this workflow never substitutes a stored scenario.
Acceptance tests must be supplied by the caller and run only for trusted code.
"""

import difflib
import json
import re
import urllib.error
import urllib.request
from uuid import uuid4
from typing import TypedDict

from ai.agent.graph_runtime import END, StateGraph, runtime_info
from ai.agent.progress import track_node

from ai.agent.tools import compile_and_test_c_module, run_c_tests, write_workspace_file
from ai.defect.infer.predict import predict
from ai.rag.retriever import CodeRAGRetriever


def _generate_repair(code, objective, findings, rules, feedback, model):
    prompt = (
        "Repair this C module. Preserve its public function signatures and intended behavior. "
        "Return only complete C source, without markdown. Never modify the acceptance tests.\n"
        f"Objective: {objective}\nFindings: {json.dumps(findings)}\n"
        f"Secure coding references: {json.dumps(rules)}\n"
        f"Compiler/test feedback: {json.dumps(feedback)}\nSource:\n{code}"
    )
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps({"model": model, "prompt": prompt, "stream": False}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        result = json.load(response)
    if result.get("error"):
        raise ValueError(result["error"])
    source = result.get("response", "").strip()
    fenced = re.fullmatch(r"```(?:c|cpp)?\s*\n([\s\S]*?)\n```", source)
    if fenced:
        source = fenced[1]
    if not source or "```" in source:
        raise ValueError("Ollama returned empty or incomplete C source.")
    return source


class ReviewState(TypedDict, total=False):
    code: str
    original_code: str
    rules: list
    history: list
    trace: list
    attempt: int
    error: str | None
    report: dict
    repair_source: str


def review_code(code, *, test_code="", objective="Repair defects while preserving behavior",
                repair=False, model="qwen2.5-coder:7b", max_attempts=2,
                detector_mode="hybrid", sanitize=False, reference_key=None, progress=None, caller_code="",
                retry_on_detector=True):
    """Run supplied C code through official LangGraph nodes and return evidence.

    Plan -> Retrieve -> Build -> Verify -> (Refine -> Build -> Verify) -> Deliver.
    Tests stay fixed. No tests means review only. Host execution is for trusted
    code; the HTTP layer separately requires an explicit trusted-execution flag.
    """
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Provide nonempty C source.")
    if not isinstance(caller_code, str) or len(caller_code.encode("utf-8")) > 512 * 1024:
        raise ValueError("Caller context must be C text of at most 512 KiB.")
    if not 1 <= max_attempts <= 5:
        raise ValueError("max_attempts must be between one and five")
    if detector_mode not in {"rules", "hybrid", "neural", "neural_full"}:
        raise ValueError("Unknown detector mode")
    reference = None
    if reference_key is not None:
        from ai.agent.scenarios import TASK_SCENARIOS
        reference = TASK_SCENARIOS.get(reference_key)
        if reference is None or code.strip() != reference["initial_vulnerable_code"].strip():
            raise ValueError("Reference repair requires the unchanged selected practice problem. Use local AI repair for edited or custom code.")
        repair = True
    review_dir = f"user_review/{uuid4().hex}"
    filename = f"{review_dir}/module.c"

    def plan(state):
        return {"original_code": state["code"], "attempt": 0,
                "history": [], "trace": ["plan"], "error": None, "repair_source": "none"}

    def retrieve(state):
        rules = CodeRAGRetriever(use_neural=False, security_only=True).retrieve(objective + "\n" + state["code"], top_k=3)
        return {"rules": rules, "trace": state["trace"] + ["retrieve"]}

    def build(state):
        write_workspace_file(filename, state["code"])
        return {"trace": state["trace"] + ["build"]}

    def verify(state):
        syntax = compile_and_test_c_module(filename)
        tests = run_c_tests(filename, test_code, sanitize=sanitize, caller_code=caller_code) if test_code else {
            "passed": False, "executed": False, "stderr": "No acceptance tests supplied."
        }
        verdict = predict(state["code"], mode=detector_mode)
        record = {"attempt": state["attempt"], "source": state["code"],
                  "repair_source": state["repair_source"], "detector": verdict, "syntax": syntax, "tests": tests}
        return {"history": state["history"] + [record],
                "trace": state["trace"] + [f"verify({state['attempt']}:{verdict['label']})"]}

    def route(state):
        last = state["history"][-1]
        detector_alert = bool(last["detector"]["findings"]) or last["detector"]["label"] == "defect"
        needs_repair = (not last["syntax"]["syntax_valid"] or (retry_on_detector and detector_alert)
                        or bool(test_code) and not last["tests"]["passed"])
        if reference and state["attempt"] > 0:
            return "deliver"
        if reference and state["attempt"] == 0:
            needs_repair = True
        if repair and needs_repair and state["attempt"] < max_attempts and not state["error"]:
            return "refine"
        return "deliver"

    def refine(state):
        last = state["history"][-1]
        if reference:
            return {"code": reference["repaired_secure_code"], "attempt": state["attempt"] + 1,
                    "repair_source": "stored_reference",
                    "trace": state["trace"] + ["refine(stored_reference)"]}
        try:
            repair_objective = objective
            if caller_code:
                repair_objective += "\nRead-only caller context. Return only the focal module.\n" + caller_code
            candidate = _generate_repair(state["code"], repair_objective, last["detector"]["findings"],
                                         state["rules"], {"syntax": last["syntax"], "tests": last["tests"]}, model)
            return {"code": candidate, "attempt": state["attempt"] + 1, "repair_source": "ollama",
                    "trace": state["trace"] + ["refine(ollama)"]}
        except (OSError, ValueError, urllib.error.URLError) as exc:
            return {"error": f"Local repair failed: {exc}",
                    "trace": state["trace"] + ["refine(error)"]}

    def after_refine(state):
        return "deliver" if state["error"] else "build"

    def deliver(state):
        last = state["history"][-1]
        if test_code and not last["tests"]["passed"]:
            for earlier in reversed(state["history"][:-1]):
                if earlier["syntax"]["syntax_valid"] and earlier["tests"]["passed"]:
                    last = earlier
                    write_workspace_file(filename, last["source"])
                    break
        selected_code = last["source"]
        checked = last["syntax"]["syntax_valid"] and last["tests"]["passed"] and not last["detector"]["findings"]
        status = "REVIEW_REQUIRED"
        if checked and last["detector"]["label"] == "clean":
            status = "CHECKS_PASSED"
        elif checked and last["detector"]["label"] == "unknown":
            status = "CHECKS_PASSED_REVIEW_REQUIRED"
        report = {
            "status": status, "error": state["error"],
            "repair_source": last["repair_source"],
            "selected_attempt": last["attempt"], "retry_on_detector": retry_on_detector,
            "reference_key": reference_key,
            "repair_explanation": reference["repair_explanation"] if reference else None,
            "api_changed": reference.get("api_changed", False) if reference else False,
            "candidate_available": last["attempt"] > 0 and selected_code != state["original_code"],
            "caller_code": caller_code, "detector_scope": "focal_module",
            "source_file": filename, "original_code": state["original_code"], "result_code": selected_code,
            "diff": "".join(difflib.unified_diff(state["original_code"].splitlines(True), selected_code.splitlines(True),
                                               fromfile="original.c", tofile="reviewed.c")),
            "history": state["history"], "retrieved_rules": state["rules"],
            "execution_trace": state["trace"] + ["deliver"], "graph": runtime_info(),
        }
        write_workspace_file(f"{review_dir}/report.json", json.dumps(report, indent=2))
        return {"report": report}

    graph = StateGraph(ReviewState)
    for name, node in (("plan", plan), ("retrieve", retrieve), ("build", build),
                       ("verify", verify), ("refine", refine), ("deliver", deliver)):
        graph.add_node(name, track_node(name, node, progress))
    graph.set_entry_point("plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "build")
    graph.add_edge("build", "verify")
    graph.add_conditional_edges("verify", route, {"refine": "refine", "deliver": "deliver"})
    graph.add_conditional_edges("refine", after_refine, {"build": "build", "deliver": "deliver"})
    graph.add_edge("deliver", END)
    return graph.compile().invoke({"code": code}, config={"recursion_limit": 40})["report"]
