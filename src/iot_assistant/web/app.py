"""Веб-приложение FastAPI для демонстрации голосового помощника IoT."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from iot_assistant.assistant.pipeline import IoTVoiceAssistant
from iot_assistant.config import CACHE_DIR, FIGURES_DIR, REPORTS_DIR, ensure_project_dirs
from iot_assistant.experiments.run_experiments import run_all_experiments

STATIC_DIR = Path(__file__).resolve().parent / "static"
TTS_DIR = CACHE_DIR / "tts"


class TextCommandRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Текст голосовой команды")
    epsilon: float = Field(2.0, gt=0.05, le=100.0, description="Бюджет приватности epsilon")


class StatePatchRequest(BaseModel):
    updates: dict[str, Any]


class ModeSwitchRequest(BaseModel):
    use_dp_nlu: bool | None = None
    tts_voice: str | None = None


def create_app() -> FastAPI:
    """Создаёт и настраивает экземпляр FastAPI."""
    ensure_project_dirs()
    TTS_DIR.mkdir(parents=True, exist_ok=True)
    STATIC_DIR.mkdir(parents=True, exist_ok=True)

    app = FastAPI(
        title="Голосовой помощник для IoT",
        description="Нейро-символическое моделирование, каузальный вывод и дифференциальная приватность",
        version="0.1.0",
    )

    assistant = IoTVoiceAssistant()
    app.state.assistant = assistant

    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/state")
    def get_state() -> dict[str, Any]:
        asst: IoTVoiceAssistant = app.state.assistant
        return {
            "state": asst.simulator.state.to_dict(),
            "use_dp_nlu": asst.use_dp_nlu,
            "tts_voice": asst.voice.tts_voice,
            "nlu_meta": asst.nlu.training_meta,
            "ontology_rules": asst.ontology.describe_rules(),
            "budget_spent_total": asst.privacy.tracker.spent_epsilon,
        }

    @app.post("/api/state")
    def update_state(req: StatePatchRequest) -> dict[str, Any]:
        asst: IoTVoiceAssistant = app.state.assistant
        for k, v in req.updates.items():
            if hasattr(asst.simulator.state, k):
                current = getattr(asst.simulator.state, k)
                setattr(asst.simulator.state, k, float(v) if isinstance(current, float) else int(v))
        asst.simulator.step()
        return {"state": asst.simulator.state.to_dict()}

    @app.post("/api/reset")
    def reset_state() -> dict[str, Any]:
        asst: IoTVoiceAssistant = app.state.assistant
        asst.simulator.reset()
        return {"state": asst.simulator.state.to_dict()}

    @app.post("/api/mode")
    def switch_mode(req: ModeSwitchRequest) -> dict[str, Any]:
        asst: IoTVoiceAssistant = app.state.assistant
        res: dict[str, Any] = {}
        if req.use_dp_nlu is not None:
            res.update(asst.switch_nlu_mode(req.use_dp_nlu))
        if req.tts_voice is not None:
            from iot_assistant.voice.asr_tts import PIPER_VOICES

            if req.tts_voice in PIPER_VOICES:
                asst.voice.tts_voice = req.tts_voice
        res["tts_voice"] = asst.voice.tts_voice
        return res

    @app.post("/api/command")
    def run_text_command(req: TextCommandRequest) -> dict[str, Any]:
        asst: IoTVoiceAssistant = app.state.assistant
        resp = asst.process_text_command(req.text, epsilon=req.epsilon, tts_output_dir=TTS_DIR)
        return resp.to_dict()

    @app.post("/api/voice")
    async def run_voice_command(
        audio: UploadFile = File(...),
        epsilon: float = Form(2.0),
    ) -> dict[str, Any]:
        asst: IoTVoiceAssistant = app.state.assistant
        raw = await audio.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Пустой аудиофайл")
        suffix = Path(audio.filename or "voice.webm").suffix or ".webm"
        resp = asst.process_voice_bytes(raw, suffix=suffix, epsilon=epsilon, tts_output_dir=TTS_DIR)
        return resp.to_dict()

    @app.post("/api/wake")
    async def run_wake_listener(
        audio: UploadFile = File(...),
        wake_words: str = Form("игорь,ассистент,дом,помощник"),
        active_window: bool = Form(False),
        epsilon: float = Form(2.0),
    ) -> dict[str, Any]:
        asst: IoTVoiceAssistant = app.state.assistant
        raw = await audio.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Пустой аудиофайл")
        suffix = Path(audio.filename or "wake.wav").suffix or ".wav"
        words = [w.strip() for w in wake_words.split(",") if w.strip()]
        return asst.process_wake_audio(
            audio_bytes=raw,
            suffix=suffix,
            wake_words=words,
            active_window=active_window,
            epsilon=epsilon,
            tts_output_dir=TTS_DIR,
        )

    @app.get("/api/audio/{filename}")
    def get_tts_audio(filename: str) -> FileResponse:
        safe_name = Path(filename).name
        file_path = TTS_DIR / safe_name
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Аудиофайл не найден")
        return FileResponse(path=str(file_path), media_type="audio/wav")

    @app.post("/api/experiments")
    def trigger_experiments() -> dict[str, Any]:
        summary = run_all_experiments()
        figures = sorted(p.name for p in FIGURES_DIR.glob("*.png"))
        return {"summary": summary, "figures": figures}

    @app.get("/api/experiments")
    def get_experiments() -> dict[str, Any]:
        summary_file = REPORTS_DIR / "experiment_summary.json"
        figures = sorted(p.name for p in FIGURES_DIR.glob("*.png"))
        summary = None
        if summary_file.exists():
            import json

            summary = json.loads(summary_file.read_text(encoding="utf-8"))
        return {"summary": summary, "figures": figures}

    return app


app = create_app()
