"""Compatibility launcher. The redesigned workbench lives in run_studio.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_studio import AutonomousStudioHandler, main

if __name__ == "__main__":
    main()
