"""Analyze a trusted C file, execute acceptance tests and optionally repair locally."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai.agent.repair import review_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--tests", type=Path, help="C acceptance-test source containing main()")
    parser.add_argument("--objective", default="Repair C defects while preserving the public API")
    parser.add_argument("--repair", action="store_true", help="Request repairs from local Ollama")
    parser.add_argument("--model", default="qwen2.5-coder:7b")
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--mode", choices=["hybrid", "neural", "rules"], default="hybrid")
    parser.add_argument("--sanitize", action="store_true", help="Require AddressSanitizer and UBSan support")
    parser.add_argument("--caller", type=Path, help="Read-only caller translation unit linked during trusted tests")
    parser.add_argument("--advisory-detector", action="store_true", help="Keep detector warnings in the report without triggering retries")
    args = parser.parse_args()
    report = review_code(args.file.read_text(encoding="utf-8"),
                         test_code=args.tests.read_text(encoding="utf-8") if args.tests else "",
                         caller_code=args.caller.read_text(encoding="utf-8") if args.caller else "",
                         retry_on_detector=not args.advisory_detector,
                         objective=args.objective, repair=args.repair, model=args.model,
                         max_attempts=args.attempts, detector_mode=args.mode, sanitize=args.sanitize)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
