"""Measure when identical callee text has different outcomes with different callers."""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from benchmark_repair_pilot import ROOT
from ai.defect.infer.predict import predict

# Each pair uses the same callee. The only change is in its caller.
CASES = [
    ("minutes", "x / 60", "elapsed(x)", "elapsed(x * 60)", "elapsed", [(1,1),(5,5),(0,0)]),
    ("percent", "x / 100", "scale(x)", "scale(x * 10)", "scale", [(10,1),(90,9),(0,0)]),
    ("one_based_index", "x + 1", "display(x)", "display(x - 1)", "display", [(1,1),(4,4),(8,8)]),
    ("double_discount", "x - 5", "discount(discount(x))", "discount(x)", "discount", [(20,15),(10,5),(6,1)]),
    ("inclusive_limit", "x <= 10", "allowed(x + 1)", "allowed(x)", "allowed", [(10,1),(9,1),(11,0)]),
    ("reverse_sign", "-x", "negate(negate(x))", "negate(x)", "negate", [(3,-3),(-4,4),(0,0)]),
]


def main():
    compiler = shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        raise RuntimeError("C compiler required")
    rows = []
    for name, body, old, new, function, examples in CASES:
        callee = f"int {function}(int x) {{ return {body}; }}"
        detector = predict(callee, mode="neural", strict=True)
        condition = " && ".join(f"run({x}) == ({y})" for x,y in examples)
        for version, call in [("original",old),("reference",new)]:
            caller = f"int {function}(int);\nint run(int x) {{ return {call}; }}"
            with tempfile.TemporaryDirectory(dir=ROOT/"workspace") as tmp:
                folder=Path(tmp)
                for file,source in [("callee.c",callee),("caller.c",caller),
                                    ("test.c",f"int run(int); int main(void) {{ return !({condition}); }}")]:
                    (folder/file).write_text(source)
                exe=folder/"fixture.exe"
                subprocess.run([compiler,"-std=c11","caller.c","callee.c","test.c","-o",exe],
                               cwd=folder,check=True,capture_output=True,timeout=15)
                result=subprocess.run([exe],cwd=folder,timeout=5)
            rows.append(dict(task=name,version=version,callee=callee,caller=caller,
                             callee_score=detector["defect_probability"],callee_label=detector["label"],
                             functional_pass=result.returncode==0))
            if (result.returncode==0) != (version=="reference"):
                raise AssertionError(name)
    (ROOT/"results/multifile_contracts.json").write_text(json.dumps(rows,indent=2))
    print(f"Validated {len(rows)} linked builds across {len(CASES)} caller changes")


if __name__ == "__main__":
    main()
