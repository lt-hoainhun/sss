"""Step 4: Launch the SemanticNewsRec Web UI and FastAPI server."""

import sys
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config


def main() -> None:
    cfg = load_config()
    api_cfg = cfg["api"]
    print(f"[demo] Starting SemanticNewsRec UI at http://{api_cfg['host']}:{api_cfg['port']}")
    uvicorn.run(
        "src.api.app:app",
        host=api_cfg["host"],
        port=int(api_cfg["port"]),
        reload=False,
    )


if __name__ == "__main__":
    main()
