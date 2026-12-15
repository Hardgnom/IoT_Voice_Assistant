"""Сквозной пайплайн голосового помощника для IoT."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re
from typing import Any
import uuid

import pandas as pd

from iot_assistant.causal.engine import CausalEngine
from iot_assistant.config import AssistantConfig, DATA_DIR, ensure_project_dirs
from iot_assistant.iot.simulator import SmartHomeSimulator, SmartHomeState
from iot_assistant.neuro_symbolic.neural_nlu import NeuralNLU
from iot_assistant.neuro_symbolic.ontology import IoTOntology
from iot_assistant.neuro_symbolic.symbolic_validator import SymbolicValidator
from iot_assistant.privacy.dp_mechanisms import PrivacyEngineIoT
from iot_assistant.voice.asr_tts import VoiceProcessor


@dataclass
class AssistantResponse:
    """Структурированный ответ ассистента со всеми этапами рассуждения."""

    input_text: str
    intent: str
    confidence: float
    top_k_intents: list[tuple[str, float]]
    epsilon: float
    private_state_snapshot: dict[str, Any]
    budget_spent_total: float
    causal_insights: list[str]
    causal_estimates: list[dict[str, Any]]
    root_causes: list[str]
    ontology_relations: list[str]
    z3_status: str
    allowed: bool
    repaired: bool
    violated_rules: list[str]
    applied_updates: dict[str, int]
    new_state: dict[str, Any]
    reply_text: str
    audio_url: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class IoTVoiceAssistant:
    """Объединяет голос, нейро-символику, каузальный вывод и дифференциальную приватность."""

    def __init__(self, config: AssistantConfig | None = None, use_dp_nlu: bool = False) -> None:
        ensure_project_dirs()
        self.config = config or AssistantConfig()
        self.simulator = SmartHomeSimulator()
        self.ontology = IoTOntology()
        self.validator = SymbolicValidator()
        self.causal = CausalEngine()
        self.privacy = PrivacyEngineIoT()
        self.voice = VoiceProcessor(
            model_size=self.config.whisper_model_size,
            language=self.config.whisper_language,
            tts_voice=self.config.default_tts_voice,
        )

        # Загружаем или генерируем базовый исторический лог для каузальных оценок
        log_path = DATA_DIR / "iot_observational_log.csv"
        if log_path.exists():
            self.observational_df = pd.read_csv(log_path)
        else:
            self.observational_df = SmartHomeSimulator.generate_observational_dataset(
                n_samples=self.config.casual_sample_size, seed=42
            )
            self.observational_df.to_csv(log_path, index=False)

        # Загружаем обученную модель NLU (стандартную или DP-SGD)
        self.nlu = NeuralNLU()
        target_path = self.config.nlu_dp_model_path if use_dp_nlu else self.config.nlu_model_path
        if not self.nlu.load(target_path):
            if use_dp_nlu:
                self.nlu, _ = self.privacy.train_nlu_with_dp(
                    target_epsilon=3.0, target_delta=self.config.default_delta
                )
            else:
                self.nlu.train_standard()
            self.nlu.save(target_path)

        self.use_dp_nlu = use_dp_nlu

    def switch_nlu_mode(self, use_dp_nlu: bool) -> dict[str, Any]:
        """Переключает NLU между обычной моделью и моделью, обученной с Opacus DP-SGD."""
        target_path = self.config.nlu_dp_model_path if use_dp_nlu else self.config.nlu_model_path
        if not self.nlu.load(target_path):
            if use_dp_nlu:
                self.nlu, _ = self.privacy.train_nlu_with_dp(
                    target_epsilon=3.0, target_delta=self.config.default_delta
                )
            else:
                self.nlu.train_standard()
            self.nlu.save(target_path)
        self.use_dp_nlu = use_dp_nlu
        return {"use_dp_nlu": self.use_dp_nlu, "training_meta": self.nlu.training_meta}

    def process_text_command(
        self,
        text: str,
        epsilon: float | None = None,
        tts_output_dir: Path | None = None,
    ) -> AssistantResponse:
        """Выполняет полный цикл обработки команды: NLU -> DP -> Каузальный вывод -> Z3 -> IoT."""
        eps = float(epsilon if epsilon is not None else self.config.default_epsilon)

        # 1. Нейронное распознавание намерения (NLU)
        nlu_pred = self.nlu.predict(text)

        # 2. Локальная дифференциальная приватность (LDP) снимка телеметрии перед каузальным анализом
        private_snapshot = self.privacy.privatize_state(self.simulator.state, epsilon=eps)
        private_df = self.privacy.privatize_telemetry_dataframe(self.observational_df, epsilon=eps)

        # 3. Каузальный анализ: оценка интервенции do(action) и диагностика первопричин
        causal_report = self.causal.evaluate_action_impact(
            df=private_df,
            proposed_updates=nlu_pred.proposed_updates,
            state=self.simulator.state,
        )
        root_causes = self.causal.diagnose_anomaly(self.simulator.state)

        # 4. Символьный слой: запрос к RDF-онтологии + формальная проверка и ремонт плана в Z3
        ontology_links = self.ontology.query_device_constraints(nlu_pred.ontology_device)
        validation = self.validator.validate_and_repair(
            state=self.simulator.state,
            proposed_updates=nlu_pred.proposed_updates,
            causal_inefficient=bool(causal_report["inefficient_action"]),
            ontology_links=ontology_links,
        )

        # 5. Исполнение безопасного плана в симуляторе IoT.
        # Диагностические команды только читают состояние и не должны менять его.
        diagnostic_intents = {
            "check_energy",
            "check_smoke",
            "check_water_leak",
            "check_presence",
            "diagnose_problem",
        }
        if nlu_pred.intent not in diagnostic_intents:
            if validation.allowed and validation.safe_updates:
                self.simulator.apply_action(validation.safe_updates)
            else:
                self.simulator.step()

        # 6. Формирование понятного ответа на русском языке
        reply_parts: list[str] = []
        state = self.simulator.state
        if nlu_pred.intent == "check_energy":
            reply_parts.append(
                f"Текущее энергопотребление дома: {state.power_kw:.3f} кВт."
            )
        elif nlu_pred.intent == "check_smoke":
            if state.smoke_alarm:
                reply_parts.append("Внимание! Датчик дыма сообщает о задымлении.")
            else:
                reply_parts.append("Датчик дыма не обнаруживает задымления.")
        elif nlu_pred.intent == "check_water_leak":
            if state.water_leak:
                reply_parts.append(
                    "Внимание! Датчик протечки обнаружил воду. "
                    "Рекомендую перекрыть водяной клапан."
                )
            else:
                reply_parts.append("Датчик протечки не обнаруживает утечку воды.")
        elif nlu_pred.intent == "check_presence":
            if state.presence:
                reply_parts.append("Система фиксирует присутствие человека дома.")
            else:
                reply_parts.append("Система не фиксирует присутствие человека дома.")
        elif nlu_pred.intent == "diagnose_problem":
            reply_parts.append("Диагностика умного дома:")
            reply_parts.extend(root_causes)
        elif nlu_pred.intent == "leave_home" and not validation.repaired:
            reply_parts.append(
                "Режим ухода из дома активирован: климат, свет и окна переведены в безопасный экономичный режим, входная дверь заперта."
            )
        elif nlu_pred.intent == "return_home" and not validation.repaired:
            reply_parts.append(
                "С возвращением домой! Режим присутствия включён, входная дверь разблокирована, включён свет в гостиной."
            )
        else:
            if validation.repaired:
                reply_parts.append(validation.explanation_ru)
            elif validation.allowed:
                reply_parts.append(f"Команда «{nlu_pred.intent}» выполнена безопасно.")
            else:
                reply_parts.append(validation.explanation_ru)

            if causal_report["insights"]:
                reply_parts.extend(causal_report["insights"])

        reply_text = " ".join(reply_parts)

        audio_url: str | None = None
        if tts_output_dir is not None:
            wav_name = f"reply_{uuid.uuid4().hex[:8]}.wav"
            wav_path = self.voice.synthesize_to_wav(
                reply_text, tts_output_dir / wav_name, voice_name=self.voice.tts_voice
            )
            if wav_path is not None:
                audio_url = f"/api/audio/{wav_name}"

        return AssistantResponse(
            input_text=text,
            intent=nlu_pred.intent,
            confidence=nlu_pred.confidence,
            top_k_intents=nlu_pred.top_k,
            epsilon=eps,
            private_state_snapshot=private_snapshot,
            budget_spent_total=self.privacy.tracker.spent_epsilon,
            causal_insights=causal_report["insights"],
            causal_estimates=causal_report["estimates"],
            root_causes=root_causes,
            ontology_relations=ontology_links,
            z3_status=validation.z3_status,
            allowed=validation.allowed,
            repaired=validation.repaired,
            violated_rules=validation.violated_rules,
            applied_updates=validation.safe_updates,
            new_state=self.simulator.state.to_dict(),
            reply_text=reply_text,
            audio_url=audio_url,
        )

    def process_voice_bytes(
        self,
        audio_bytes: bytes,
        suffix: str = ".webm",
        epsilon: float | None = None,
        tts_output_dir: Path | None = None,
    ) -> AssistantResponse:
        """Распознаёт речь из аудиофайла и пропускает через весь пайплайн помощника."""
        tr = self.voice.transcribe_bytes(audio_bytes, suffix=suffix)
        recognized = tr.text or "проверь состояние датчиков"
        return self.process_text_command(
            text=recognized,
            epsilon=epsilon,
            tts_output_dir=tts_output_dir,
        )

    @staticmethod
    def extract_wake_command(
        text: str,
        wake_words: list[str] | None = None,
        active_window: bool = False,
    ) -> tuple[bool, str]:
        """Проверяет наличие триггерного слова и выделяет текст команды.

        Возвращает ``(triggered, command_text)``:
        - если найдено триггерное слово и после него есть команда -> ``(True, command)``;
        - если произнесено только триггерное слово -> ``(True, "")``;
        - если триггера нет, но открыто окно ожидания (``active_window=True``) -> ``(True, text)``;
        - иначе -> ``(False, text)``.
        """
        raw = text.strip()
        if not raw:
            return False, ""

        words = [w.strip().lower().replace("ё", "е") for w in (wake_words or ["игорь", "ассистент", "дом", "помощник"]) if w.strip()]
        norm = raw.lower().replace("ё", "е")

        for w in words:
            pattern = re.compile(rf"(?:^|[\s,.;:!?\"'«»\-])({re.escape(w)})(?:$|[\s,.;:!?\"'«»\-])")
            m = pattern.search(norm)
            if m:
                after = raw[m.end(1) :].strip(" ,.;:!?\"'«»-")
                return True, after

        if active_window:
            return True, raw
        return False, raw

    def process_wake_audio(
        self,
        audio_bytes: bytes,
        suffix: str = ".wav",
        wake_words: list[str] | None = None,
        active_window: bool = False,
        epsilon: float | None = None,
        tts_output_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Обрабатывает сегмент речи из постоянного фонового прослушивания по триггерному слову."""
        tr = self.voice.transcribe_bytes(audio_bytes, suffix=suffix)
        recognized = tr.text.strip()
        triggered, cmd = self.extract_wake_command(
            recognized, wake_words=wake_words, active_window=active_window
        )

        if not triggered:
            return {
                "triggered": False,
                "awaiting_followup": False,
                "recognized_text": recognized,
                "command_text": "",
                "response": None,
            }

        if not cmd:
            ack_text = "Да, слушаю вашу команду."
            audio_url: str | None = None
            if tts_output_dir is not None:
                wav_name = f"ack_{uuid.uuid4().hex[:8]}.wav"
                wav_path = self.voice.synthesize_to_wav(
                    ack_text, tts_output_dir / wav_name, voice_name=self.voice.tts_voice
                )
                if wav_path is not None:
                    audio_url = f"/api/audio/{wav_name}"
            return {
                "triggered": True,
                "awaiting_followup": True,
                "recognized_text": recognized,
                "command_text": "",
                "ack_text": ack_text,
                "audio_url": audio_url,
                "response": None,
            }

        resp = self.process_text_command(
            text=cmd,
            epsilon=epsilon,
            tts_output_dir=tts_output_dir,
        )
        return {
            "triggered": True,
            "awaiting_followup": False,
            "recognized_text": recognized,
            "command_text": cmd,
            "response": resp.to_dict(),
        }
