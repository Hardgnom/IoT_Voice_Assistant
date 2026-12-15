"""Набор модульных и интеграционных тестов для курсовой работы."""

from __future__ import annotations

from fastapi.testclient import TestClient

from iot_assistant.assistant.pipeline import IoTVoiceAssistant
from iot_assistant.causal.engine import CausalEngine
from iot_assistant.iot.simulator import SmartHomeSimulator, SmartHomeState
from iot_assistant.neuro_symbolic.neural_nlu import NeuralNLU
from iot_assistant.neuro_symbolic.ontology import IoTOntology
from iot_assistant.neuro_symbolic.symbolic_validator import SymbolicValidator
from iot_assistant.privacy.dp_mechanisms import PrivacyEngineIoT
from iot_assistant.web.app import create_app


def test_simulator_dataset_and_physics() -> None:
    sim = SmartHomeSimulator()
    sim.reset(window_open=0, heater=1, presence=1, temp_c=18.0)
    for _ in range(5):
        sim.step(noise_std=0.0)
    assert sim.state.temp_c > 18.0
    assert sim.state.power_kw > 1.8

    df = SmartHomeSimulator.generate_observational_dataset(n_samples=300, seed=7)
    assert len(df) == 300
    assert {"presence", "heater", "window_open", "temp_c", "co2_ppm", "power_kw"}.issubset(df.columns)


def test_causal_discovery_and_inference() -> None:
    df = SmartHomeSimulator.generate_observational_dataset(n_samples=600, seed=42)
    causal = CausalEngine()
    graph, metrics = causal.discover_graph(df, alpha=0.05)
    assert graph.number_of_nodes() == len(CausalEngine.CORE_NODES)
    assert metrics.f1 > 0.45

    est_closed = causal.estimate_intervention_effect(
        df, treatment="heater", outcome="temp_c", condition_col="window_open", condition_val=0
    )
    assert est_closed.ate > 1.5

    p_high_power = causal.estimate_discrete_do_probability(df, treatment="heater", outcome_high_col="high_power")
    assert p_high_power > 0.5


def test_symbolic_z3_and_ontology() -> None:
    ontology = IoTOntology()
    rels = ontology.query_device_constraints("Heater")
    assert any("conflictsWith" in r for r in rels)

    validator = SymbolicValidator()

    # Сценарий 1: одновременный нагрев и охлаждение -> Z3 чинит план (выключает AC)
    st1 = SmartHomeState(ac=1, presence=1, window_open=0)
    res1 = validator.validate_and_repair(st1, {"heater": 1})
    assert res1.allowed is True
    assert res1.repaired is True
    assert res1.safe_updates.get("ac") == 0
    assert res1.z3_status == "sat"

    # Сценарий 2: датчик дыма + попытка заблокировать дверь -> Z3 запрещает блокировку
    st2 = SmartHomeState(smoke_alarm=1, door_locked=0, presence=1)
    res2 = validator.validate_and_repair(st2, {"door_locked": 1})
    assert res2.repaired is True
    assert res2.safe_updates.get("door_locked") == 0


def test_neural_nlu_and_dp_sgd() -> None:
    nlu = NeuralNLU()
    metrics = nlu.train_standard(epochs=35, seed=42)
    assert metrics["accuracy"] >= 0.80

    pred = nlu.predict("включи обогреватель пожалуйста")
    assert pred.intent == "turn_on_heater"
    assert pred.proposed_updates == {"heater": 1}

    privacy = PrivacyEngineIoT(seed=42)
    dp_nlu, dp_metrics = privacy.train_nlu_with_dp(
        target_epsilon=5.0, target_delta=1e-4, epochs=25, seed=42
    )
    assert dp_metrics["achieved_epsilon"] <= 5.5
    assert dp_metrics["accuracy"] >= 0.50
    assert dp_nlu.is_trained


def test_ldp_and_end_to_end_pipeline_and_web() -> None:
    assistant = IoTVoiceAssistant()
    assistant.simulator.reset(window_open=1, heater=0, presence=1, temp_c=18.0)
    resp = assistant.process_text_command("включи обогреватель", epsilon=2.0)

    assert resp.intent == "turn_on_heater"
    assert resp.repaired is True
    assert resp.applied_updates.get("window_open") == 0
    assert resp.applied_updates.get("heater") == 1
    assert resp.budget_spent_total > 0

    client = TestClient(create_app())
    r_state = client.get("/api/state")
    assert r_state.status_code == 200

    r_cmd = client.post("/api/command", json={"text": "открой окно", "epsilon": 3.0})
    assert r_cmd.status_code == 200
    assert r_cmd.json()["intent"] == "open_window"


def test_wake_word_detection_and_endpoint() -> None:
    # 1. Слитная фраза: триггер + команда
    trig, cmd = IoTVoiceAssistant.extract_wake_command("Ассистент, включи обогреватель")
    assert trig is True
    assert cmd == "включи обогреватель"

    trig_name, cmd_name = IoTVoiceAssistant.extract_wake_command("Игорь, открой окно")
    assert trig_name is True
    assert cmd_name == "открой окно"

    # 2. Только триггерное слово -> режим ожидания следующей фразы
    trig_only, cmd_only = IoTVoiceAssistant.extract_wake_command("Дом")
    assert trig_only is True
    assert cmd_only == ""

    # 3. Фоновая речь без триггера -> игнорируется
    trig_bg, _ = IoTVoiceAssistant.extract_wake_command("сегодня хорошая погода")
    assert trig_bg is False

    # 4. Активное окно ожидания после произнесения триггера
    trig_win, cmd_win = IoTVoiceAssistant.extract_wake_command("открой окно", active_window=True)
    assert trig_win is True
    assert cmd_win == "открой окно"

    # 5. Интеграция /api/wake с реальным синтезированным WAV
    from pathlib import Path
    from iot_assistant.voice.asr_tts import VoiceProcessor

    tmp_wav = Path(r"D:\IoT_Voice_Assistant\.cache\test_wake.wav")
    VoiceProcessor.synthesize_to_wav("Ассистент включи свет", tmp_wav)
    client = TestClient(create_app())
    with tmp_wav.open("rb") as f:
        resp = client.post(
            "/api/wake",
            files={"audio": ("wake.wav", f, "audio/wav")},
            data={"wake_words": "ассистент,дом", "active_window": "false", "epsilon": "2.0"},
        )
    tmp_wav.unlink(missing_ok=True)
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["triggered"] is True
    assert payload["response"]["intent"] == "turn_on_light"


def test_leave_and_return_home_commands() -> None:
    assistant = IoTVoiceAssistant()
    assistant.simulator.reset(
        presence=1, heater=1, ac=0, window_open=1, light_living=1, door_locked=0, smoke_alarm=0
    )

    # Уход из дома: отключает климат/свет/окна, выставляет presence=0 и запирает дверь
    res_leave = assistant.process_text_command("я ухожу из дома", epsilon=2.0)
    assert res_leave.intent == "leave_home"
    assert res_leave.allowed is True
    assert res_leave.new_state["presence"] == 0
    assert res_leave.new_state["heater"] == 0
    assert res_leave.new_state["window_open"] == 0
    assert res_leave.new_state["light_living"] == 0
    assert res_leave.new_state["door_locked"] == 1

    # Возвращение домой из режима отсутствия: presence=1, разблокировка двери и приветственный свет
    res_return = assistant.process_text_command("я вернулся домой", epsilon=2.0)
    assert res_return.intent == "return_home"
    assert res_return.allowed is True
    assert res_return.new_state["presence"] == 1
    assert res_return.new_state["door_locked"] == 0
    assert res_return.new_state["light_living"] == 1

    # Уход из дома при датчике дыма: приборы выключаются, но Z3 не даёт запереть дверь
    assistant.simulator.reset(presence=1, heater=1, light_living=1, door_locked=0, smoke_alarm=1)
    res_smoke = assistant.process_text_command("я ухожу из дома", epsilon=2.0)
    assert res_smoke.intent == "leave_home"
    assert res_smoke.repaired is True
    assert res_smoke.new_state["heater"] == 0
    assert res_smoke.new_state["door_locked"] == 0
