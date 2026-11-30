"""Milestone 3: Workspace file tools and trusted-code test execution.

Provides workspace-scoped tools for the autonomous software engineering workflow:
  1. `write_workspace_file`: Jailed file creation/modification inside `workspace/`
  2. `read_workspace_file`: Safe file inspection inside `workspace/`
  3. `list_workspace_files`: Inventory of generated prototype artifacts
  4. `run_functional_tests`: Automated subprocess test runner with strict timeout
  5. `compile_and_test_c_module`: Compiles generated C code with GCC (if available)
     and executes compiled C acceptance tests.

Working-directory restrictions do not isolate arbitrary code from the host OS.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
from contextlib import contextmanager
from uuid import uuid4
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

WORKSPACE_DIR = PROJECT_ROOT / "workspace"
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)


def _resolve_safe_path(filename: str) -> Path:
    """Ensure target path stays strictly inside the isolated `workspace/` folder."""
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    ws_root = WORKSPACE_DIR.resolve()
    target = (ws_root / filename).resolve()
    if not target.is_relative_to(ws_root) or target == ws_root:
        raise ValueError(
            f"[SECURITY VIOLATION] Path traversal blocked: '{filename}' escapes workspace sandbox."
        )
    return target


def write_workspace_file(filename: str, content: str) -> Dict[str, Any]:
    """Write or overwrite a file safely inside `workspace/`."""
    target = _resolve_safe_path(filename)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return {
        "tool": "write_workspace_file",
        "filename": filename,
        "path": str(target),
        "bytes_written": len(content.encode("utf-8")),
        "status": "success",
    }


def read_workspace_file(filename: str) -> str:
    """Read a file safely from `workspace/`."""
    target = _resolve_safe_path(filename)
    if not target.exists():
        raise FileNotFoundError(f"Workspace file not found: {filename}")
    return target.read_text(encoding="utf-8")


def list_workspace_files() -> List[str]:
    """List all relative file paths currently inside `workspace/`."""
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    ws_root = WORKSPACE_DIR.resolve()
    return sorted(
        str(p.relative_to(ws_root))
        for p in ws_root.rglob("*")
        if p.is_file() and not p.name.endswith((".pyc", ".o", ".out", ".exe"))
    )


def validate_c_syntax_structure(c_code: str) -> Dict[str, Any]:
    """Lightweight structural C syntax check (balanced braces, semicolons, signature)."""
    open_braces = c_code.count("{")
    close_braces = c_code.count("}")
    open_parens = c_code.count("(")
    close_parens = c_code.count(")")
    has_func = bool(re.search(r"\b(int|void|char|static|size_t)[\s\*]+[a-zA-Z_][a-zA-Z0-9_]*\s*\(", c_code))

    passed = (
        open_braces > 0
        and open_braces == close_braces
        and open_parens == close_parens
        and has_func
    )
    return {
        "syntax_valid": passed,
        "balanced_braces": open_braces == close_braces,
        "balanced_parens": open_parens == close_parens,
        "has_function_signature": has_func,
    }


def compile_and_test_c_module(c_filename: str) -> Dict[str, Any]:
    """Use a real compiler as the syntax authority; lexical checks are advisory."""
    source = read_workspace_file(c_filename)
    structural = validate_c_syntax_structure(source)
    compiler = shutil.which("gcc") or shutil.which("clang")
    result = {"compiler": Path(compiler).name if compiler else "unavailable",
              "syntax_valid": False, "compiler_stderr": "", "structural_check": structural}
    if not compiler:
        return {**result, "compiler_stderr": "C compiler unavailable; syntax was not verified."}
    try:
        with _temporary_build() as folder:
            wrapper = Path(folder) / "syntax.c"
            wrapper.write_text(C_HEADERS + source, encoding="utf-8")
            proc = subprocess.run([compiler, "-std=c11", "-fsyntax-only", "-Wall", str(wrapper)],
                                  capture_output=True, text=True, timeout=10, cwd=folder)
            return {**result, "syntax_valid": proc.returncode == 0,
                    "compiler_stderr": proc.stderr.strip() or (
                        f"Compiler exited with code {proc.returncode}." if proc.returncode else "")}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {**result, "compiler_stderr": str(exc)}



def run_functional_tests(test_script_name: str, timeout_sec: int = 5) -> Dict[str, Any]:
    """Execute a Python functional/unit test script inside `workspace/` with timeout."""
    target = _resolve_safe_path(test_script_name)
    if not target.exists():
        return {
            "tool": "run_functional_tests",
            "script": test_script_name,
            "passed": False,
            "returncode": -1,
            "stdout": "",
            "stderr": f"Test script '{test_script_name}' does not exist in workspace.",
        }

    try:
        proc = subprocess.run(
            [sys.executable, str(target)],
            cwd=str(WORKSPACE_DIR.resolve()),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        return {
            "tool": "run_functional_tests",
            "script": test_script_name,
            "passed": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except subprocess.TimeoutExpired:
        return {
            "tool": "run_functional_tests",
            "script": test_script_name,
            "passed": False,
            "returncode": -1,
            "stdout": "",
            "stderr": f"Execution timed out after {timeout_sec} seconds.",
        }


@contextmanager
def _temporary_build():
    """Create a private build folder using ordinary inherited Windows permissions."""
    path = _resolve_safe_path(f"c_tests_{uuid4().hex}")
    path.mkdir()
    try:
        yield str(path)
    finally:
        if path.resolve().is_relative_to(WORKSPACE_DIR.resolve()):
            shutil.rmtree(path)


C_HEADERS = """#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>
#include <limits.h>
"""


def run_c_tests(c_filename: str, test_code: str, timeout_sec: int = 10,
                sanitize: bool = False, caller_code: str = "") -> Dict[str, Any]:
    """Compile and execute C acceptance tests in a fresh temporary directory.

    Working-directory isolation and timeouts are not an OS security sandbox.
    Execute only trusted demonstration code on the host.
    Missing compilers, build failures, crashes and timeouts all fail the check.
    """
    source = read_workspace_file(c_filename)
    compiler = shutil.which("gcc") or shutil.which("clang")
    result = {"passed": False, "returncode": None, "stdout": "", "stderr": "",
              "compiler": compiler, "executed": False, "sanitizers": sanitize}
    if not compiler:
        return {**result, "stderr": "C compiler unavailable; executable tests were not run."}
    try:
        with _temporary_build() as folder:
            path = Path(folder)
            program = path / "test.c"
            executable = path / ("test.exe" if sys.platform == "win32" else "test")
            program.write_text(C_HEADERS + source + "\n" + test_code, encoding="utf-8")
            flags = ["-std=c11", "-Wall", "-Wextra", "-Werror=implicit-function-declaration"]
            if sanitize:
                flags += ["-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-g"]
            sources = [str(program)]
            if caller_code:
                caller = path / "caller.c"
                caller.write_text(caller_code, encoding="utf-8")
                sources.append(str(caller))
            build = subprocess.run([compiler, *flags, *sources, "-o", str(executable)],
                                   capture_output=True, text=True, timeout=timeout_sec, cwd=folder)
            if build.returncode:
                return {**result, "returncode": build.returncode, "stderr": build.stderr or f"Compiler exited with code {build.returncode}; check toolchain dependencies and execution permissions.",
                        "stage": "compile"}
            run = subprocess.run([str(executable)], capture_output=True, text=True,
                                 timeout=timeout_sec, cwd=folder)
            return {**result, "passed": run.returncode == 0, "returncode": run.returncode,
                    "stdout": run.stdout.strip(), "stderr": run.stderr.strip(),
                    "executed": True, "stage": "execute"}
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {**result, "stderr": str(exc), "stage": "execution_error"}


def main():
    parser = argparse.ArgumentParser(description="Milestone 3: Workspace Tools & Sandbox Test Runner Demo.")
    parser.add_argument("--list", action="store_true", help="List files in workspace")
    args = parser.parse_args()

    if args.list:
        print(json.dumps({"workspace_files": list_workspace_files()}, indent=2))
        return

    # Quick self-test of Milestone 3 sandbox tools
    write_res = write_workspace_file(
        "m3_smoke.c",
        "int add_safe(int a, int b) {\n    return a + b;\n}\n",
    )
    write_workspace_file(
        "test_m3_smoke.py",
        "from pathlib import Path\nsrc = Path('m3_smoke.c').read_text()\nassert 'add_safe' in src\nprint('M3 Sandbox Functional Check: OK')\n",
    )
    c_check = compile_and_test_c_module("m3_smoke.c")
    test_res = run_functional_tests("test_m3_smoke.py")
    print(
        json.dumps(
            {
                "milestone": "M3: Tool-Enabled Execution Agent",
                "write_result": write_res,
                "c_syntax_check": c_check,
                "functional_test_result": test_res,
                "workspace_inventory": list_workspace_files(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
