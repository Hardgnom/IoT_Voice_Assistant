"""Голосовой модуль: локальный ASR (Faster-Whisper) и нейросетевой TTS (Piper + fallback SAPI5)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import tempfile
import uuid
import wave

import numpy as np
import soundfile as sf
import torch

PIPER_VOICES: dict[str, tuple[str, str]] = {
    "dmitri": (
        "ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium.onnx",
        "ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium.onnx.json",
    ),
    "denis": (
        "ru/ru_RU/denis/medium/ru_RU-denis-medium.onnx",
        "ru/ru_RU/denis/medium/ru_RU-denis-medium.onnx.json",
    ),
    "ruslan": (
        "ru/ru_RU/ruslan/medium/ru_RU-ruslan-medium.onnx",
        "ru/ru_RU/ruslan/medium/ru_RU-ruslan-medium.onnx.json",
    ),
    "irina": (
        "ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx",
        "ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx.json",
    ),
}

_PIPER_CACHE: dict[str, object] = {}


@dataclass
class TranscriptionResult:
    """Результат распознавания речи."""

    text: str
    language: str
    probability: float
    backend: str


def _normalize_text_for_ru_tts(text: str) -> str:
    """Преобразует технические обозначения (CO2, °C, кВт, Z3) в естественное русское произношение."""
    replacements = [
        (r"°\s*C", " градусов цельсия"),
        (r"\bCO2\b", "цэ о два"),
        (r"\bCO₂\b", "цэ о два"),
        (r"\bppm\b", "пи пи эм"),
        (r"\bкВт\b", "киловатт"),
        (r"\bZ3\b", "зэт три"),
        (r"\bSAT\b", "выполнимо"),
        (r"\bUNSAT\b", "невыполнимо"),
        (r"\bDoWhy\b", "Ду Уай"),
        (r"turn_on_heater", "включение обогревателя"),
        (r"turn_off_heater", "выключение обогревателя"),
        (r"turn_on_ac", "включение кондиционера"),
        (r"turn_off_ac", "выключение кондиционера"),
        (r"open_window", "открытие окна"),
        (r"close_window", "закрытие окна"),
        (r"turn_on_light", "включение света"),
        (r"turn_off_light", "выключение света"),
        (r"turn_on_humidifier", "включение увлажнителя"),
        (r"lock_door", "запирание двери"),
        (r"unlock_door", "открытие двери"),
        (r"leave_home", "уход из дома"),
        (r"return_home", "возвращение домой"),
        (r"diagnose_problem", "диагностика дома"),
    ]
    cleaned = text
    for pattern, repl in replacements:
        cleaned = re.sub(pattern, repl, cleaned)
    cleaned = re.sub(r"([+-]?\d+)\.(\d+)", r"\1 целых \2", cleaned)
    return cleaned.strip()


class VoiceProcessor:
    """Обеспечивает распознавание русской речи и нейросетевой синтез голосового ответа."""

    def __init__(self, model_size: str = "base", language: str = "ru", tts_voice: str = "dmitri") -> None:
        self.model_size = model_size
        self.language = language
        self.tts_voice = tts_voice if tts_voice in PIPER_VOICES else "dmitri"
        self._whisper_model = None

    def _get_whisper_model(self):
        """Ленивая загрузка модели Faster-Whisper с кэшированием на диске D:."""
        if self._whisper_model is None:
            from faster_whisper import WhisperModel

            from iot_assistant.config import CACHE_DIR

            device = "cuda" if torch.cuda.is_available() else "cpu"
            compute_type = "float16" if device == "cuda" else "int8"
            download_root = str(CACHE_DIR / "hf" / "whisper")
            try:
                self._whisper_model = WhisperModel(
                    self.model_size,
                    device=device,
                    compute_type=compute_type,
                    download_root=download_root,
                )
            except Exception:
                self._whisper_model = WhisperModel(
                    self.model_size,
                    device="cpu",
                    compute_type="int8",
                    download_root=download_root,
                )
        return self._whisper_model

    @staticmethod
    def _get_piper_voice(voice_name: str = "dmitri"):
        """Загружает и кэширует локальную нейросетевую модель голоса Piper."""
        key = voice_name if voice_name in PIPER_VOICES else "dmitri"
        if key not in _PIPER_CACHE:
            from huggingface_hub import hf_hub_download
            from piper_tts import PiperVoice

            from iot_assistant.config import CACHE_DIR

            onnx_rel, cfg_rel = PIPER_VOICES[key]
            piper_dir = CACHE_DIR / "hf" / "piper"
            piper_dir.mkdir(parents=True, exist_ok=True)
            onnx_path = hf_hub_download("rhasspy/piper-voices", onnx_rel, local_dir=piper_dir)
            cfg_path = hf_hub_download("rhasspy/piper-voices", cfg_rel, local_dir=piper_dir)
            _PIPER_CACHE[key] = PiperVoice.load(onnx_path, cfg_path)
        return _PIPER_CACHE[key]

    @staticmethod
    def _decode_with_pyav(path: Path, target_sr: int = 16000) -> np.ndarray:
        """Декодирует аудио (webm/ogg/mp3/m4a) в моно float32 массив через PyAV."""
        import av

        resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_sr)
        chunks: list[np.ndarray] = []
        with av.open(str(path), mode="r") as container:
            audio_stream = next((s for s in container.streams if s.type == "audio"), None)
            if audio_stream is None:
                return np.zeros(0, dtype=np.float32)
            for frame in container.decode(audio_stream):
                for out_frame in resampler.resample(frame):
                    chunks.append(out_frame.to_ndarray().reshape(-1))
            for out_frame in resampler.resample(None):
                chunks.append(out_frame.to_ndarray().reshape(-1))
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32)

    def transcribe_file(self, audio_path: str | Path) -> TranscriptionResult:
        """Распознаёт речь из аудиофайла (.wav, .webm, .ogg, .mp3)."""
        model = self._get_whisper_model()
        path = Path(audio_path)
        audio_input: str | np.ndarray = str(path)

        if path.suffix.lower() == ".wav":
            try:
                data, sr = sf.read(str(path), dtype="float32")
                if data.ndim > 1:
                    data = data.mean(axis=1)
                if sr != 16000 and len(data) > 0:
                    from math import gcd
                    from scipy.signal import resample_poly

                    g = gcd(16000, sr)
                    data = resample_poly(data, 16000 // g, sr // g).astype(np.float32)
                audio_input = data
            except Exception:
                audio_input = str(path)
        else:
            try:
                audio_input = self._decode_with_pyav(path, target_sr=16000)
            except Exception:
                audio_input = str(path)

        if isinstance(audio_input, np.ndarray) and len(audio_input) > 0:
            pad = np.zeros(2400, dtype=np.float32)  # 150 мс тишины, чтобы не обрезать первый слог
            audio_input = np.concatenate([pad, audio_input, pad]).astype(np.float32)

        use_vad = isinstance(audio_input, str) or (
            isinstance(audio_input, np.ndarray) and len(audio_input) > 16000 * 8
        )
        segments, info = model.transcribe(
            audio_input,
            language=self.language,
            initial_prompt=(
                "Игорь, ассистент, дом, помощник, включи обогреватель, кондиционер, свет, "
                "увлажнитель, открой окно, закрой дверь, я ухожу из дома, я вернулся домой."
            ),
            vad_filter=use_vad,
            beam_size=5,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return TranscriptionResult(
            text=text,
            language=getattr(info, "language", self.language),
            probability=round(float(getattr(info, "language_probability", 1.0)), 3),
            backend=f"faster-whisper-{self.model_size}",
        )

    def transcribe_bytes(self, audio_bytes: bytes, suffix: str = ".webm") -> TranscriptionResult:
        """Сохраняет байты аудио во временный файл и распознаёт речь."""
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(audio_bytes)
            tmp_path = Path(tmp.name)
        try:
            return self.transcribe_file(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    @staticmethod
    def record_microphone(duration_sec: float = 4.0, sample_rate: int = 16000) -> Path:
        """Записывает фрагмент с системного микрофона и сохраняет в WAV."""
        import sounddevice as sd

        recording = sd.rec(
            int(duration_sec * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
        )
        sd.wait()
        out_path = Path(tempfile.gettempdir()) / f"iot_mic_{uuid.uuid4().hex[:8]}.wav"
        sf.write(str(out_path), np.squeeze(recording), sample_rate)
        return out_path

    @staticmethod
    def synthesize_to_wav(text: str, out_path: Path, voice_name: str = "dmitri") -> Path | None:
        """Синтезирует естественный голосовой ответ в WAV через нейросеть Piper (с fallback на SAPI5)."""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        spoken_text = _normalize_text_for_ru_tts(text)

        # 1. Основной движок: локальная нейросетевая модель Piper
        try:
            voice = VoiceProcessor._get_piper_voice(voice_name)
            with wave.open(str(out_path), "wb") as wf:
                voice.synthesize_wav(spoken_text, wf)
            if out_path.exists() and out_path.stat().st_size > 44:
                return out_path
        except Exception:
            pass

        # 2. Резервный вариант: системный синтезатор Windows SAPI5 (pyttsx3)
        try:
            import pyttsx3

            try:
                import pythoncom

                pythoncom.CoInitialize()
            except Exception:
                pythoncom = None

            try:
                engine = pyttsx3.init()
                for v in engine.getProperty("voices"):
                    v_name = (getattr(v, "name", "") or "").lower()
                    v_id = (getattr(v, "id", "") or "").lower()
                    if "russian" in v_name or "irina" in v_name or "ru" in v_id:
                        engine.setProperty("voice", v.id)
                        break
                engine.setProperty("rate", 175)
                engine.save_to_file(spoken_text, str(out_path))
                engine.runAndWait()
                engine.stop()
            finally:
                if pythoncom is not None:
                    try:
                        pythoncom.CoUninitialize()
                    except Exception:
                        pass

            if out_path.exists() and out_path.stat().st_size > 44:
                return out_path
        except Exception:
            return None
        return None
