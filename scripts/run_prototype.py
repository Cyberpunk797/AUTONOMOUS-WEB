"""Milestone 5: Bounded End-to-End Autonomous Prototype Showcase (`scripts/run_prototype.py`).

Executes the complete 5-Milestone architecture specified in `AutonomousWeb.pdf`:
  - Milestone 1: CodeBERT + LoRA Defect Detection Verifier
  - Milestone 2: Semantic RAG Retrieval over Local Security Knowledge Base
  - Milestone 3: Isolated Workspace File Tools & GCC/Unit Test Runner
  - Milestone 4: LangGraph Stateful Orchestration with Conditional Self-Repair
  - Milestone 5: Multi-Scenario End-to-End Prototype Evaluation & Report Generation

Usage:
  python scripts/run_prototype.py                  # Run flagship Auth Query scenario
  python scripts/run_prototype.py --all            # Run all 3 scenarios & benchmark suite
  python scripts/run_prototype.py --task packet_alloc
"""

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.agent.graph import TASK_SCENARIOS, run_autonomous_task
from ai.defect.config import METRICS_FILE, RESULTS_DIR
from ai.rag.evaluate_rag import evaluate_rag


def _probability(value):
    return "unavailable" if value is None else f"{value:.4f}"


def _print_scenario_execution(state: dict) -> None:
    print("=" * 76)
    print(f" TASK SCENARIO : {state['task_key'].upper()} -> workspace/{state['target_filename']}")
    print("=" * 76)
    print(f"Objective      : {state['objective']}")
    print(f"Graph Backend  : {state['orchestrator_backend']}")

    print("\n[STAGE 1 & 3: PLANNER NODE — AUTONOMOUS TASK DECOMPOSITION]")
    for step in state["subtasks"]:
        print(f"  {step}")

    print("\n[STAGE 2: RETRIEVER NODE (M2 RAG) — LOCAL KNOWLEDGE BASE MATCHING]")
    for doc in state["rag_context"]:
        print(
            f"  * [{doc['id']}] {doc['title']} ({doc['cwe']}) "
            f"| Similarity: {doc['similarity_score']:.4f}"
        )
        print(f"    Rule: {doc['rule']}")

    print("\n[STAGE 4–6: BUILD -> TEST -> CODEBERT+LoRA VERIFY -> SELF-REPAIR LOOP]")
    for rec in state["history"]:
        it = rec["iteration"]
        stage_label = "INITIAL BUILD (Naive Generation)" if it == 1 else "REFINED BUILD (RAG-Guided Self-Repair)"
        print(f"\n  --- Iteration {it}: {stage_label} ---")
        for line in rec["code"].strip().splitlines():
            print(f"    | {line}")
        print(
            f"    [M3 Compiler Check] : {'PASS' if rec['syntax_valid'] else 'FAIL'} "
            f"(via {rec['compiler_used']})"
        )
        print(
            f"    [M3 Unit Test Run]  : {'PASS' if rec['functional_test_passed'] else 'FAIL'} "
            f"({rec['functional_stdout']})"
        )
        print(
            f"    [M1 CodeBERT+LoRA]  : Label = {rec['dl_label'].upper()} "
            f"(Defect Prob: {_probability(rec['defect_probability'])} | Clean Prob: {_probability(rec['clean_probability'])})"
        )
        print(f"    [Detector Engine]  : {rec['detector_engine']} | {rec['fallback_reason'] or 'available'}")
        print(f"    [M4 Router Decision]: {rec['action_taken']}")

    print("\n[STAGE 7: DELIVER NODE — VERIFIED PROTOTYPE ARTIFACTS]")
    print(f"  Final Status    : {state['status']}")
    print(f"  Execution Trace : {' -> '.join(state['execution_trace'])}")
    print(f"  Workspace Files : {', '.join(state['workspace_files'])}")
    print("=" * 76 + "\n")


def run_all_and_save_report(selected_tasks: list) -> dict:
    start_t = time.perf_counter()

    # 1. Load Milestone 1 empirical metrics
    m1_metrics = {}
    if METRICS_FILE.exists():
        with open(METRICS_FILE, "r", encoding="utf-8") as f:
            m1_metrics = json.load(f)

    # 2. Run Milestone 2 RAG evaluation
    rag_eval = evaluate_rag()

    # 3. Run Milestone 3-5 Autonomous Loop across selected tasks
    scenario_runs = []
    for t_key in selected_tasks:
        final_state = run_autonomous_task(task_key=t_key)
        _print_scenario_execution(final_state)
        scenario_runs.append(final_state)

    elapsed_s = round(time.perf_counter() - start_t, 3)

    total_tasks = len(scenario_runs)
    initial_defects_caught = sum(
        1 for r in scenario_runs if r["history"][0]["dl_label"] == "defect"
    )
    successful_repairs = sum(
        1
        for r in scenario_runs
        if r["status"] == "DELIVERED_VERIFIED" and r["history"][-1]["dl_label"] == "clean"
    )
    functional_pass_count = sum(
        1 for r in scenario_runs if r["test_result"].get("passed", False)
    )

    summary_report = {
        "project": "Autonomous Web — Full M1 to M5 System Evaluation",
        "author": "Rishabh Choudhary (S24CSEU1564)",
        "milestone_status": {
            "M1_Deep_Learning_Verifier": "Implemented; see measured checks",
            "M2_Knowledge_Layer_RAG": "Implemented; see measured checks",
            "M3_Tool_Enabled_Workspace_Agent": "Implemented; see measured checks",
            "M4_LangGraph_Stateful_Orchestration": "Implemented; see measured checks",
            "M5_Bounded_End_To_End_Prototype": "Implemented; see measured checks",
        },
        "system_level_metrics": {
            "total_scenarios_evaluated": total_tasks,
            "initial_vulnerabilities_detected": initial_defects_caught,
            "evaluation_scope": "Three stored demo repairs; not an unseen-code benchmark",
            "autonomous_self_repair_success_rate": round(successful_repairs / max(total_tasks, 1), 4),
            "final_functional_test_pass_rate": round(functional_pass_count / max(total_tasks, 1), 4),
            "avg_iterations_to_converge": round(
                sum(len(r["history"]) for r in scenario_runs) / max(total_tasks, 1), 2
            ),
            "tasks_requiring_review": sum(r["status"] != "DELIVERED_VERIFIED" for r in scenario_runs),
            "total_pipeline_runtime_seconds": elapsed_s,
        },
        "historical_m1_training_summary": m1_metrics.get("results", {}),
        "m2_rag_retrieval_summary": rag_eval.get("metrics", {}),
        "m5_scenario_executions": [
            {
                "task_key": r["task_key"],
                "objective": r["objective"],
                "target_file": f"workspace/{r['target_filename']}",
                "test_file": f"workspace/{r['test_filename']}",
                "status": r["status"],
                "iterations": len(r["history"]),
                "execution_trace": r["execution_trace"],
                "retrieved_rag_rules": [
                    {"id": d["id"], "title": d["title"], "similarity_score": d["similarity_score"]}
                    for d in r["rag_context"]
                ],
                "iteration_history": r["history"],
            }
            for r in scenario_runs
        ],
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / "e2e_evaluation_v3.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2)

    print("============================================================================")
    print("       MILESTONE 5 — END-TO-END EVALUATION SUMMARY (SECTION 7 METRICS)      ")
    print("============================================================================")
    sys_m = summary_report["system_level_metrics"]
    print(f"  Scenarios Evaluated             : {sys_m['total_scenarios_evaluated']}")
    print(f"  Initial Defects Caught  : {sys_m['initial_vulnerabilities_detected']} / {total_tasks}")
    print(f"  Self-Repair Success Rate (M4)   : {sys_m['autonomous_self_repair_success_rate'] * 100:.1f}%")
    print(f"  Final Functional Test Pass Rate : {sys_m['final_functional_test_pass_rate'] * 100:.1f}%")
    print(f"  RAG Top-1 Retrieval Accuracy    : {rag_eval['metrics']['top1_accuracy'] * 100:.1f}% (MRR: {rag_eval['metrics']['mrr']:.4f})")
    print(f"  Average Iterations to Deliver   : {sys_m['avg_iterations_to_converge']}")
    print(f"  Tasks Requiring Review          : {sys_m['tasks_requiring_review']}")
    print(f"  Saved Full Evaluation Log       : {out_file}")
    print("============================================================================")

    return summary_report


def main():
    parser = argparse.ArgumentParser(
        description="Autonomous Web — Milestone 2-5 End-to-End Prototype Runner"
    )
    parser.add_argument(
        "--task",
        type=str,
        default="auth_query",
        choices=list(TASK_SCENARIOS.keys()),
        help="Single task scenario to run (default: auth_query)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all 3 bounded task scenarios (auth_query, packet_alloc, device_session)",
    )
    args = parser.parse_args()

    tasks = list(TASK_SCENARIOS.keys()) if args.all else [args.task]
    run_all_and_save_report(tasks)


if __name__ == "__main__":
    main()
