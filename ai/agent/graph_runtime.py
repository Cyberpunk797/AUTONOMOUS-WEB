"""One explicit dependency boundary for official LangGraph execution."""

from importlib.metadata import version

try:
    from langgraph.graph import END, StateGraph
except ImportError as exc:
    raise RuntimeError(
        "Official LangGraph is required. Run scripts/setup_runtime.ps1 "
        "or install requirements.txt in your Python environment."
    ) from exc

BACKEND = "langgraph.graph.StateGraph"


def runtime_info():
    """Report the framework actually imported; there is no imitation backend."""
    return {"backend": BACKEND, "version": version("langgraph"), "official": True}
