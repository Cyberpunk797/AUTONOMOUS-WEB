"""Agent package. Graph imports are lazy so tools do not load ML models."""

from ai.agent.tools import (
    WORKSPACE_DIR, write_workspace_file, read_workspace_file,
    list_workspace_files, run_functional_tests, compile_and_test_c_module, run_c_tests,
)


def build_autonomous_graph():
    """Load orchestration only when requested."""
    from ai.agent.graph import build_autonomous_graph as build
    return build()


def run_autonomous_task(*args, **kwargs):
    """Load orchestration only when requested."""
    from ai.agent.graph import run_autonomous_task as run
    return run(*args, **kwargs)
