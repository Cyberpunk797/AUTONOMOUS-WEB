"""Integration checks for the official graph, local API, and executable reviews."""

import json
from io import BytesIO
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest.mock import patch
from zipfile import ZipFile

from ai.agent.graph import build_autonomous_graph
from ai.agent.graph_runtime import runtime_info
from ai.agent.repair import review_code
from scripts.run_studio import AutonomousStudioHandler

SOURCE = "int add(int a, int b) { return a + b; }\n"
TESTS = "int main(void) { assert(add(2, 3) == 5); return 0; }"


class OfficialGraphTests(unittest.TestCase):
    def test_progress_follows_real_repair_loop(self):
        events = []
        with patch("ai.agent.repair._generate_repair", return_value=SOURCE):
            review_code("int add(int a, int b) { return 0; }", test_code=TESTS,
                        detector_mode="rules", repair=True, progress=events.append)
        starts = [event["stage"] for event in events if event["phase"] == "started"]
        self.assertEqual(starts, ["plan", "retrieve", "build", "verify", "refine", "build", "verify", "deliver"])
        for start, end in zip(events[::2], events[1::2]):
            self.assertEqual(start["stage"], end["stage"])
            self.assertEqual(end["phase"], "completed")

    def test_demo_compiles_with_official_langgraph(self):
        graph = build_autonomous_graph()
        self.assertTrue(type(graph).__module__.startswith("langgraph."))
        self.assertTrue(runtime_info()["official"])

    def test_actual_review_graph_executes_c_tests(self):
        result = review_code(SOURCE, test_code=TESTS, detector_mode="rules")
        self.assertTrue(result["history"][-1]["tests"]["executed"])
        self.assertTrue(result["history"][-1]["tests"]["passed"])
        self.assertEqual(result["execution_trace"], ["plan", "retrieve", "build", "verify(0:unknown)", "deliver"])
        self.assertEqual(result["status"], "CHECKS_PASSED_REVIEW_REQUIRED")

    def test_refinement_rebuilds_and_retests_the_same_contract(self):
        broken = "int add(int a, int b) { return 0; }\n"
        with patch("ai.agent.repair._generate_repair", return_value=SOURCE):
            result = review_code(broken, test_code=TESTS, detector_mode="rules", repair=True)
        self.assertFalse(result["history"][0]["tests"]["passed"])
        self.assertTrue(result["history"][-1]["tests"]["passed"])
        self.assertEqual(result["execution_trace"].count("build"), 2)
        self.assertIn("refine(ollama)", result["execution_trace"])
        self.assertIn("+int add", result["diff"])


class StudioApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), AutonomousStudioHandler)
        cls.worker = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.worker.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.worker.join(timeout=5)

    def request(self, path, body=None, extra_headers=None):
        headers = {"Content-Type": "application/json", "X-Autonomous-Web": "studio", **(extra_headers or {})}
        request = urllib.request.Request(self.url + path, data=json.dumps(body).encode() if body is not None else None, headers=headers)
        return urllib.request.urlopen(request, timeout=15)

    def assert_http_error(self, code, path, body, headers=None):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.request(path, body, headers)
        self.assertEqual(caught.exception.code, code)
        caught.exception.close()

    def test_static_workbench_replaces_game_interface(self):
        with self.request("/") as response:
            html = response.read().decode()
        self.assertIn("Review your code.", html)
        self.assertNotIn("Minecraft", html)
        with self.request("/app.js") as response:
            self.assertEqual(response.status, 200)

    def test_status_is_official_and_evaluations_are_saved_data(self):
        with self.request("/api/status") as response:
            self.assertTrue(json.load(response)["graph"]["official"])
        with self.request("/api/evaluations") as response:
            self.assertIn("reports", json.load(response))

    def test_cross_origin_execution_is_blocked(self):
        self.assert_http_error(403, "/api/review", {"code": SOURCE}, {"Origin": "https://unrelated.example"})

    def test_tests_require_explicit_trusted_execution(self):
        self.assert_http_error(400, "/api/review", {"code": SOURCE, "tests": TESTS, "execute_tests": True})

    def test_review_returns_actual_graph_trace(self):
        with self.request("/api/review", {"code": SOURCE, "mode": "rules"}) as response:
            report = json.load(response)
        self.assertEqual(report["execution_trace"][-1], "deliver")
        self.assertIsNone(report["history"][0]["detector"]["defect_probability"])

    def test_site_build_serves_verified_preview_and_zip(self):
        brief = "Garden club\nA place to grow.\nActivities | <script>alert(1)</script>"
        with self.request("/api/build_site/stream", {"brief": brief, "palette": "forest"}) as response:
            events = [json.loads(line) for line in response]
        self.assertEqual([item["stage"] for item in events if item.get("phase") == "started"],
                         ["plan", "build", "verify", "deliver"])
        result = events[-1]["result"]
        self.assertIn("All section links resolve", result["checks"])
        with self.request(result["preview"]) as response:
            preview = response.read()
            self.assertIn("frame-ancestors 'self'", response.headers["Content-Security-Policy"])
        self.assertIn(b"&lt;script&gt;", preview)
        self.assertNotIn(b"<script>", preview)
        with self.request(result["download"]) as response:
            zipped = response.read()
        with ZipFile(BytesIO(zipped)) as archive:
            self.assertEqual(archive.read("index.html"), preview)
            self.assertIn(b"#102820", archive.read("styles.css"))

    def test_stream_sends_progress_before_result_and_preserves_json_api(self):
        entered = threading.Event()
        release = threading.Event()

        def paused_review(*args, progress, **kwargs):
            progress({"type": "stage", "stage": "plan", "phase": "started"})
            entered.set()
            release.wait(5)
            progress({"type": "stage", "stage": "plan", "phase": "completed"})
            return {"status": "test"}

        with patch("scripts.run_studio.review_code", side_effect=paused_review):
            try:
                with self.request("/api/review/stream", {"code": SOURCE}) as response:
                    self.assertIn("application/x-ndjson", response.headers["Content-Type"])
                    self.assertTrue(entered.wait(2))
                    self.assertEqual(json.loads(response.readline())["phase"], "started")
                    release.set()
                    events = [json.loads(line) for line in response]
                    self.assertEqual(events[-1], {"type": "result", "result": {"status": "test"}})
            finally:
                release.set()

    def test_stream_errors_remain_valid_events_and_release_lock(self):
        def broken_review(*args, progress, **kwargs):
            progress({"type": "stage", "stage": "verify", "phase": "started"})
            raise ValueError("Verification interrupted")

        with patch("scripts.run_studio.review_code", side_effect=broken_review):
            with self.request("/api/review/stream", {"code": SOURCE}) as response:
                events = [json.loads(line) for line in response]
        self.assertEqual(events[-1], {"type": "error", "error": "Verification interrupted"})
        with self.request("/api/predict", {"code": SOURCE, "mode": "rules"}) as response:
            self.assertEqual(response.status, 200)

    def test_knowledge_is_scoped_to_c_security(self):
        with self.request("/api/rag", {"query": "allocation overflow"}) as response:
            result = json.load(response)
        self.assertTrue(all(item["id"].startswith("SEC-") for item in result["results"]))

    def test_examples_include_problem_explanations(self):
        with self.request("/api/examples") as response:
            catalog = json.load(response)["examples"]
        self.assertEqual(len(catalog), 10)
        self.assertTrue(all(item["title"] and item["repair_explanation"] for item in catalog))

    def test_reference_repair_endpoint_returns_actual_repaired_source(self):
        from ai.agent.scenarios import TASK_SCENARIOS
        problem = TASK_SCENARIOS["array_access"]
        with self.request("/api/review", {"code": problem["initial_vulnerable_code"], "mode": "rules",
                                          "repair": True, "reference_key": "array_access"}) as response:
            report = json.load(response)
        self.assertEqual(report["result_code"], problem["repaired_secure_code"])
        self.assertTrue(report["candidate_available"])
        self.assertEqual(report["repair_source"], "stored_reference")
        self.assertFalse(report["history"][-1]["tests"]["executed"])

    def test_reference_repair_endpoint_rejects_an_unrelated_source(self):
        self.assert_http_error(400, "/api/review", {"code": SOURCE, "mode": "rules",
                                                   "repair": True, "reference_key": "array_access"})


if __name__ == "__main__":
    unittest.main()
