"""Точка входа для запуска веб-интерфейса из PyCharm или терминала."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "hf"))
os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / ".cache" / "torch"))

import uvicorn


def main() -> None:
    uvicorn.run("iot_assistant.web.app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
