"""Project package and optional, project-local Python dependency bootstrap.

The .runtime directory is installed by scripts/setup_runtime.ps1. Keeping it
inside the project avoids replacing packages in the user's global environment.
"""

import sys
from pathlib import Path

LOCAL_PACKAGES = Path(__file__).resolve().parents[1] / ".runtime" / "python"
if LOCAL_PACKAGES.is_dir() and str(LOCAL_PACKAGES) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGES))
