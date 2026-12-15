"""Конфигурация путей, устройств и параметров моделей проекта."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
CACHE_DIR = PROJECT_ROOT / ".cache"

# Перенаправляем кэши ML-библиотек на диск D:, чтобы не занимать диск C:
os.environ.setdefault("HF_HOME", str(CACHE_DIR / "hf"))
os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
os.environ.setdefault("UV_CACHE_DIR", str(CACHE_DIR / "uv"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


@dataclass(frozen=True)
class AssistantConfig:
    """Параметры нейро-символического голосового помощника IoT."""

    whisper_model_size: str = "base"
    whisper_language: str = "ru"
    default_tts_voice: str = "dmitri"
    default_epsilon: float = 2.0
    default_delta: float = 1e-4
    nlu_model_path: Path = MODELS_DIR / "nlu_intent_model.pt"
    nlu_dp_model_path: Path = MODELS_DIR / "nlu_intent_model_dp.pt"
    casual_sample_size: int = 1200


def ensure_project_dirs() -> None:
    """Создаёт рабочие директории проекта при их отсутствии."""
    for directory in (DATA_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR, CACHE_DIR / "hf", CACHE_DIR / "torch"):
        directory.mkdir(parents=True, exist_ok=True)
