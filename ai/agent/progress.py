"""Optional progress notifications around actual graph node execution."""

from functools import wraps


def track_node(name, node, progress=None):
    """Emit ordered events; observers never receive source or test contents."""
    if progress is None:
        return node

    @wraps(node)
    def tracked(state):
        event = {"type": "stage", "stage": name,
                 "attempt": state.get("attempt", state.get("iteration", 0))}
        progress({**event, "phase": "started"})
        try:
            result = node(state)
        except Exception:
            progress({**event, "phase": "failed"})
            raise
        progress({**event, "phase": "failed" if result.get("error") else "completed"})
        return result

    return tracked
