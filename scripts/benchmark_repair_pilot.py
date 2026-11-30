"""Grade trusted scalar C repairs on visible and reserved examples.

Use --candidates with a directory of reviewed <task>.c files to grade a model.
Without it, run fixture controls to verify the benchmark itself.
"""
import argparse
import json
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai.agent.tools import run_c_tests, write_workspace_file

# name, faulty expression, reference expression, visible pair, reserved pairs.
# Inputs are deliberately bounded. Expected outputs are independently specified.
TASKS = [
    ("absolute", "x", "abs(x)", (-3,3), [(0,0),(7,7),(-8,8)]),
    ("negative_part", "abs(x)", "x < 0 ? -x : 0", (4,0), [(-5,5),(0,0)]),
    ("positive_part", "x", "x > 0 ? x : 0", (-2,0), [(4,4),(0,0)]),
    ("sign", "x >= 0 ? 1 : -1", "(x > 0) - (x < 0)", (0,0), [(-2,-1),(3,1)]),
    ("is_even", "x % 2", "x % 2 == 0", (4,1), [(3,0),(-4,1)]),
    ("is_odd", "x % 2 == 1", "x % 2 != 0", (-3,1), [(2,0),(5,1)]),
    ("ceil_half", "x / 2", "(x + 1) / 2", (3,2), [(4,2),(7,4)]),
    ("floor_half", "(x+1)/2", "x/2", (5,2), [(4,2),(7,3)]),
    ("round_tens", "x/10*10", "(x+5)/10*10", (15,20), [(14,10),(25,30)]),
    ("ceil_tens", "x/10", "(x+9)/10", (1,1), [(10,1),(11,2),(0,0)]),
    ("last_digit", "x/10", "x%10", (17,7), [(10,0),(9,9)]),
    ("tens_digit", "x%10", "x/10%10", (123,2), [(97,9),(6,0)]),
    ("digit_sum_two", "x/10", "x/10+x%10", (24,6), [(90,9),(55,10)]),
    ("reverse_two", "x", "x%10*10+x/10", (24,42), [(10,1),(33,33)]),
    ("seconds_part", "x/60", "x%60", (62,2), [(120,0),(59,59)]),
    ("minutes_part", "x%60", "x/60", (130,2), [(59,0),(180,3)]),
    ("clamp_percent", "x", "x<0?0:x>100?100:x", (130,100), [(-1,0),(45,45)]),
    ("within_week", "x>=1 && x<7", "x>=1 && x<=7", (7,1), [(0,0),(8,0),(2,1)]),
    ("weekend", "x==7", "x==6 || x==7", (6,1), [(5,0),(7,1)]),
    ("next_weekday", "x+1", "x%7+1", (7,1), [(1,2),(6,7)]),
    ("previous_weekday", "x-1", "(x+5)%7+1", (1,7), [(2,1),(7,6)]),
    ("is_digit_ascii", "x>48 && x<=57", "x>=48 && x<=57", (48,1), [(47,0),(57,1),(58,0)]),
    ("lower_ascii", "x+32", "x>=65 && x<=90?x+32:x", (97,97), [(65,97),(90,122),(33,33)]),
    ("upper_ascii", "x-32", "x>=97 && x<=122?x-32:x", (65,65), [(97,65),(122,90),(33,33)]),
    ("is_space_tab", "x==32", "x==32 || x==9", (9,1), [(32,1),(10,0)]),
    ("square", "2*x", "x*x", (3,9), [(-4,16),(0,0)]),
    ("cube", "x*x", "x*x*x", (-2,-8), [(0,0),(3,27)]),
    ("triangle", "x*(x-1)/2", "x*(x+1)/2", (3,6), [(0,0),(4,10)]),
    ("low_nibble", "x>>4", "x & 15", (31,15), [(16,0),(5,5)]),
    ("high_nibble", "x & 15", "(x>>4) & 15", (32,2), [(15,0),(255,15)]),
]


def checks(examples):
    conditions = [f"solve({value}) == ({expected})" for value, expected in examples]
    return "int main(void) { return !(" + " && ".join(conditions) + "); }"


def grade(folder=None):
    results = []
    for name, faulty, reference, visible, reserved in TASKS:
        if folder:
            path = folder / (name + ".c")
            if not path.is_file():
                results.append(dict(task=name, outcome="missing"))
                continue
            versions = {"candidate": path.read_text(encoding="utf-8-sig")}
        else:
            versions = {label: f"int solve(int x) {{ return {expr}; }}"
                        for label, expr in [("original", faulty), ("reference", reference),
                                            ("visible_only", str(visible[1]))]}
        for label, source in versions.items():
            filename = f"research/{uuid4().hex}.c"
            write_workspace_file(filename, source)
            try:
                run = run_c_tests(filename, checks([visible]))
                hidden = run_c_tests(filename, checks(reserved))
            finally:
                (ROOT / "workspace" / filename).unlink(missing_ok=True)
            results.append(dict(task=name, version=label, visible=run, reserved=hidden))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, help="Directory of trusted C submissions")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.candidates and not args.candidates.is_dir():
        parser.error("Candidate directory does not exist")
    rows = grade(args.candidates)
    args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if not args.candidates:
        for row in rows:
            for split in ("visible", "reserved"):
                result = row[split]
                if not result["executed"] or (row["version"] == "reference" and not result["passed"]):
                    raise SystemExit(f"Fixture validation failed: {row['task']} {result}")
            if row["visible"]["passed"] != (row["version"] != "original"):
                raise SystemExit(f"Unexpected visible result for {row['task']}")
            if row["version"] == "visible_only" and row["reserved"]["passed"]:
                raise SystemExit(f"Reserved tests missed constant patch for {row['task']}")
        summary = {"tasks": len(TASKS), "versions": {}}
        for version in ("original", "reference", "visible_only"):
            subset = [row for row in rows if row["version"] == version]
            summary["versions"][version] = {split: sum(row[split]["passed"] for row in subset)
                                             for split in ("visible", "reserved")}
        summary_path = args.output.with_name(args.output.stem + "_summary.json")
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Recorded {len(rows)} task/version outcomes in {args.output}")

