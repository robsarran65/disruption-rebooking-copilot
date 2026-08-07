"""Launcher for the Disruption & Rebooking Copilot.

The project uses a ``src/`` layout, so ``app`` is not importable from the repo
root by default. This shim puts ``src/`` on ``sys.path`` and starts uvicorn,
which keeps the quickstart to a single command:

    python run.py

Equivalent without the shim:

    uvicorn app.main:app --app-dir src --reload
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))


def main() -> None:
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=os.environ.get("COPILOT_HOST", "127.0.0.1"),
        port=int(os.environ.get("COPILOT_PORT", "8000")),
        reload=os.environ.get("COPILOT_RELOAD", "1") == "1",
        reload_dirs=[str(SRC)],
    )


if __name__ == "__main__":
    main()
