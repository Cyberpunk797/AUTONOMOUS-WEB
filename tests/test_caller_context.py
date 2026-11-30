import unittest
from unittest.mock import patch

from ai.agent.repair import review_code


class CallerContextTests(unittest.TestCase):
    def test_visible_failure_guides_focal_repair_with_fixed_caller(self):
        caller = "int twice(int); int bill(int units) { return twice(units); }"
        original = "int twice(int x) { return x; }"
        repaired = "int twice(int x) { return x*2; }"
        tests = "int bill(int); int main(void){ return bill(4)!=8; }"
        with patch("ai.agent.repair._generate_repair", return_value=repaired) as generate:
            report = review_code(original, caller_code=caller, test_code=tests,
                                 repair=True, detector_mode="rules", max_attempts=1)
        self.assertIn(caller, generate.call_args.args[1])
        self.assertEqual(report["caller_code"], caller)
        self.assertEqual(report["detector_scope"], "focal_module")
        self.assertEqual([e["tests"]["passed"] for e in report["history"]], [False, True])

    def test_later_regression_keeps_previously_passing_candidate_and_checks(self):
        original = "int twice(int x) { return 0; }"
        good = "int twice(int x) { return 2*x; }"
        regression = "int twice(int x) { return x; }"
        warning = {"label":"defect","findings":[]}
        with patch("ai.agent.repair._generate_repair", side_effect=[good, regression]), patch("ai.agent.repair.predict", return_value=warning):
            report = review_code(original, test_code="int main(void){return twice(4)!=8;}",
                                 repair=True,max_attempts=2)
        self.assertEqual(report["selected_attempt"],1)
        self.assertEqual(report["result_code"],good)
        self.assertEqual([r["tests"]["passed"] for r in report["history"]],[False,True,False])
        from ai.agent.tools import read_workspace_file
        self.assertEqual(read_workspace_file(report["source_file"]),good)

    def test_advisory_detector_reports_warning_without_requesting_repair(self):
        warning = {"label":"defect","findings":[]}
        with patch("ai.agent.repair._generate_repair") as generator, patch("ai.agent.repair.predict", return_value=warning):
            report = review_code("int twice(int x) { return 2*x; }",
                                 test_code="int main(void){return twice(4)!=8;}",
                                 repair=True,retry_on_detector=False)
        generator.assert_not_called()
        self.assertEqual(report["status"],"REVIEW_REQUIRED")
        self.assertEqual(report["history"][0]["detector"],warning)
