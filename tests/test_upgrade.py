"""Regression tests for meaningful detector, execution and routing behavior."""

import unittest
from pathlib import Path
from unittest.mock import patch

from ai.agent import tools
from ai.agent.scenarios import TASK_SCENARIOS
from ai.defect.data.audit import clean_training_records
from ai.defect.eval.thresholds import binary_metrics, select_threshold
from ai.defect.infer.predict import predict
from ai.defect.infer.security import analyze_security
from ai.rag.retriever import CodeRAGRetriever


class DetectionTests(unittest.TestCase):
    def test_sql_injection_not_hidden_by_bounded_formatting(self):
        findings = analyze_security('snprintf(q, sizeof(q), "SELECT * FROM users WHERE name=\'%s\'", user);')
        self.assertIn("CWE-89", {f["cwe"] for f in findings})

    def test_comments_and_string_examples_are_not_calls(self):
        self.assertEqual(analyze_security('// strcpy(a,b);\nchar *s = "gets(x)";'), [])

    def test_unrelated_guards_do_not_cancel_unsafe_copy(self):
        self.assertTrue(analyze_security('snprintf(x, sizeof(x), "safe"); strcpy(dst, user);'))

    def test_rule_only_never_claims_neural_probability(self):
        result = predict('int add(int a, int b) { return a+b; }', mode="rules")
        self.assertEqual(result["label"], "unknown")
        self.assertIsNone(result["neural_defect_probability"])
        self.assertFalse(result["model_available"])

    def test_model_failure_is_visible_and_strict_mode_raises(self):
        with patch('ai.defect.infer.predict.load_inference_pipeline', side_effect=RuntimeError("missing weights")):
            result = predict('strcpy(dst, user);')
            self.assertEqual(result["label"], "defect")
            self.assertIn("missing weights", result["fallback_reason"])
            with self.assertRaises(RuntimeError):
                predict('strcpy(dst, user);', strict=True)

    def test_empty_input_rejected(self):
        with self.assertRaises(ValueError):
            predict(" ")


class MetricTests(unittest.TestCase):
    def test_known_confusion_matrix(self):
        metrics = binary_metrics([0, 0, 1, 1], [0.1, 0.6, 0.2, 0.9])
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(metrics["f1"], 0.5)

    def test_threshold_can_improve_accuracy(self):
        labels, scores = [0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]
        tuned = select_threshold(labels, scores, objective="accuracy")
        self.assertEqual(tuned["accuracy"], 1)

    def test_invalid_metrics_rejected(self):
        for labels, scores in (([], []), ([0], [float("nan")]), ([2], [0.5])):
            with self.assertRaises(ValueError):
                binary_metrics(labels, scores)
        with self.assertRaises(ValueError):
            select_threshold([0, 0], [0.1, 0.2])


class ToolTests(unittest.TestCase):
    def test_workspace_prefix_escape_blocked(self):
        with self.assertRaises(ValueError):
            tools._resolve_safe_path("../workspace_evil/escaped.c")

    def test_missing_compiler_does_not_pass(self):
        with patch.object(tools, "read_workspace_file", return_value="int main(void){return 0;}"), patch.object(tools.shutil, "which", return_value=None):
            self.assertFalse(tools.run_c_tests("example.c", "")["passed"])

    def test_missing_compiler_does_not_certify_syntax(self):
        with patch.object(tools, "read_workspace_file", return_value="int f(void){return 0;}"), patch.object(tools.shutil, "which", return_value=None):
            self.assertFalse(tools.compile_and_test_c_module("example.c")["syntax_valid"])

    def test_repaired_c_scenarios_execute(self):
        # An installed but broken compiler is a failure, not a skipped success.
        if not (tools.shutil.which("gcc") or tools.shutil.which("clang")):
            self.skipTest("No C compiler installed")
        for key, scenario in TASK_SCENARIOS.items():
            with self.subTest(scenario=key), patch.object(tools, "read_workspace_file", return_value=scenario["repaired_secure_code"]):
                result = tools.run_c_tests(scenario["target_filename"], scenario["c_test"])
                self.assertTrue(result["passed"], result)

    def test_executable_test_rejects_incorrect_behavior(self):
        if not (tools.shutil.which("gcc") or tools.shutil.which("clang")):
            self.skipTest("No C compiler installed")
        with patch.object(tools, "read_workspace_file", return_value="int answer(void){return 0;}"):
            result = tools.run_c_tests("example.c", "int main(void){assert(answer() == 42);return 0;}")
            self.assertTrue(result["executed"], result)
            self.assertFalse(result["passed"])


class DataTests(unittest.TestCase):
    def test_conflicts_duplicates_and_heldout_overlap_are_removed(self):
        records = [
            {"code": "int a;", "target": 0}, {"code": "int a;", "target": 1},
            {"code": "int b;", "target": 0}, {"code": "int b;", "target": 0},
            {"code": "int c;", "target": 1},
        ]
        cleaned, summary = clean_training_records(records, [{"code": "int c;"}])
        self.assertEqual(cleaned, [{"code": "int b;", "target": 0}])
        self.assertEqual(summary["conflicting_records_removed"], 2)
        self.assertEqual(summary["overlap_records_removed"], 1)


class WorkflowTests(unittest.TestCase):
    def test_rule_fallback_cannot_be_delivered_as_model_verified(self):
        from ai.agent.graph import deliver_node, route_after_verification
        state = {"dl_verification": {"label": "unknown", "model_available": False, "findings": []},
                 "test_result": {"passed": True}, "syntax_check": {"syntax_valid": True},
                 "iteration": 2, "execution_trace": []}
        self.assertEqual(route_after_verification(state), "deliver")
        self.assertEqual(deliver_node(state)["status"], "CHECKS_PASSED_REVIEW_REQUIRED")

    def test_failed_tests_prevent_verified_delivery(self):
        from ai.agent.graph import deliver_node
        state = {"dl_verification": {"label": "clean"}, "test_result": {"passed": False},
                 "syntax_check": {"syntax_valid": True}, "execution_trace": []}
        self.assertEqual(deliver_node(state)["status"], "DELIVERED_WITH_WARNINGS")

    def test_model_defect_prevents_verified_delivery_even_when_tests_pass(self):
        from ai.agent.graph import deliver_node
        state = {"dl_verification": {"label": "defect", "model_available": True, "findings": []},
                 "test_result": {"passed": True}, "syntax_check": {"syntax_valid": True},
                 "execution_trace": []}
        self.assertEqual(deliver_node(state)["status"], "DELIVERED_WITH_WARNINGS")

    def test_user_code_is_reviewed_without_fixture_substitution(self):
        from ai.agent.repair import review_code
        code = "int add(int a, int b){return a+b;}"
        with patch('ai.agent.repair.compile_and_test_c_module', return_value={"syntax_valid": True}), patch('ai.agent.repair.write_workspace_file'):
            result = review_code(code, detector_mode="rules")
        self.assertEqual(result["result_code"], code)
        self.assertEqual(result["status"], "REVIEW_REQUIRED")
        self.assertFalse(result["history"][0]["tests"]["executed"])

    def test_ollama_error_is_reported(self):
        from ai.agent.repair import review_code
        with patch('ai.agent.repair.compile_and_test_c_module', return_value={"syntax_valid": True}), patch('ai.agent.repair.write_workspace_file'), patch('ai.agent.repair._generate_repair', side_effect=OSError("offline")):
            result = review_code("void f(){gets(x);}", detector_mode="rules", repair=True)
        self.assertIn("offline", result["error"])
        self.assertEqual(len(result["history"]), 1)


class ApiTests(unittest.TestCase):
    def test_prediction_api_reports_invalid_input_and_supports_rule_mode(self):
        import json
        import threading
        import urllib.error
        import urllib.request
        from http.server import HTTPServer
        from scripts.run_minecraft_ui import AutonomousStudioHandler

        server = HTTPServer(("127.0.0.1", 0), AutonomousStudioHandler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        url = f"http://127.0.0.1:{server.server_port}/api/predict"
        try:
            request = urllib.request.Request(url, data=b'{"code":""}', headers={"Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(request, timeout=5)
            self.assertEqual(caught.exception.code, 400)
            caught.exception.close()
            request = urllib.request.Request(url, data=json.dumps({"code": "int f(void){return 0;}", "mode": "rules"}).encode(),
                                             headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=5) as response:
                result = json.load(response)
            self.assertFalse(result["model_available"])
            self.assertEqual(result["label"], "unknown")
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=5)


class RetrievalTests(unittest.TestCase):
    def test_zero_overlap_is_not_inflated_confidence(self):
        retriever = CodeRAGRetriever(use_neural=False)
        self.assertTrue(all(r["similarity_score"] == 0 for r in retriever.retrieve("zzzzunmatchedword")))
        self.assertEqual(retriever.retrieve(""), [])
        self.assertEqual(retriever.retrieve("malloc", top_k=0), [])


if __name__ == "__main__":
    unittest.main()
