"""Run the FastAPI backend inside the Streamlit process (for Streamlit Community Cloud, which
hosts only one process). Switched on with EMBEDDED_BACKEND=1 (env var or Streamlit secret).

Locally you do not need this: run `uvicorn analyst.api:app` and `streamlit run ui/app.py` as usual.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
PORT = int(os.getenv("EMBEDDED_PORT", "8000"))


def _healthy() -> bool:
    try:
        return httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def start_backend() -> str | None:
    """Start the backend once per server process. Returns an error message, or None when ready."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from analyst import config  # imported after secrets were copied into os.environ

    if not config.DB_PATH.exists():  # the sample database is generated, not stored in git
        subprocess.run([sys.executable, str(ROOT / "data" / "generate_data.py")], cwd=str(ROOT), check=True)

    if not _healthy():
        import uvicorn
        from analyst.api import app

        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning"))
        threading.Thread(target=server.run, daemon=True).start()
        for _ in range(120):  # up to ~60 s: it starts the MCP subprocess before it answers
            if _healthy():
                break
            time.sleep(0.5)
        else:
            return "The embedded backend did not start in time. Check the app logs."
    return None
