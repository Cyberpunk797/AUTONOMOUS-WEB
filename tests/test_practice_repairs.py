"""Reference repairs must follow the graph, preserve evidence, and reject edits."""

import unittest
from unittest.mock import patch

from ai.agent.repair import review_code
from ai.agent.scenarios import TASK_SCENARIOS
from ai.agent.studio_service import examples


class PracticeRepairTests(unittest.TestCase):
    def test_library_has_ten_distinct_explained_problems(self):
        catalog = examples()["examples"]
        self.assertEqual(len(catalog), 10)
        self.assertEqual(len({item["key"] for item in catalog}), len(catalog))
        for item in catalog:
            with self.subTest(problem=item["key"]):
                self.assertTrue(item["title"] and item["summary"] and item["repair_explanation"])
                self.assertNotEqual(item["vulnerable"], item["repaired"])

    def test_reference_repair_is_compiled_and_retested_without_ollama(self):
        problem = TASK_SCENARIOS["checked_add"]
        with patch("ai.agent.repair._generate_repair", side_effect=AssertionError("Reference repair must be offline")):
            result = review_code(problem["initial_vulnerable_code"], test_code=problem["c_test"],
                                 detector_mode="rules", repair=True, reference_key="checked_add")
        self.assertFalse(result["history"][0]["tests"]["passed"])
        self.assertTrue(result["history"][-1]["tests"]["passed"])
        self.assertTrue(result["candidate_available"])
        self.assertEqual(result["repair_source"], "stored_reference")
        self.assertEqual(result["result_code"], problem["repaired_secure_code"])
        self.assertIn("refine(stored_reference)", result["execution_trace"])
        self.assertEqual(len(result["history"]), 2)

    def test_explicit_reference_request_works_when_lexical_rules_abstain(self):
        problem = TASK_SCENARIOS["parse_count"]
        result = review_code(problem["initial_vulnerable_code"], detector_mode="rules", reference_key="parse_count")
        self.assertEqual(result["history"][0]["detector"]["label"], "unknown")
        self.assertTrue(result["candidate_available"])
        self.assertFalse(result["history"][-1]["tests"]["executed"])
        self.assertEqual(result["status"], "REVIEW_REQUIRED")

    def test_edited_source_is_never_replaced_by_a_canned_repair(self):
        problem = TASK_SCENARIOS["checked_add"]
        with self.assertRaisesRegex(ValueError, "unchanged"):
            review_code(problem["initial_vulnerable_code"] + "\nint custom_function(void){return 42;}",
                        reference_key="checked_add", detector_mode="rules")
        with self.assertRaises(ValueError):
            review_code("int custom(void){return 1;}", reference_key="missing", detector_mode="rules")


if __name__ == "__main__":
    unittest.main()
