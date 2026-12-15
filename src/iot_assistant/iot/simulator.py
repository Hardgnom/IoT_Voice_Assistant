"""Симулятор умного дома (IoT) со структурной каузальной моделью (SCM)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

# Истинный направленный ациклический граф (DAG) причинно-следственных связей IoT-среды.
TRUE_CAUSAL_EDGES: list[tuple[str, str]] = [
    ("presence", "light_living"),
    ("presence", "window_open"),
    ("presence", "heater"),
    ("presence", "ac"),
    ("presence", "co2_ppm"),
    ("outdoor_temp_c", "temp_c"),
    ("heater", "temp_c"),
    ("ac", "temp_c"),
    ("window_open", "temp_c"),
    ("window_open", "co2_ppm"),
    ("heater", "power_kw"),
    ("ac", "power_kw"),
    ("light_living", "power_kw"),
    ("humidifier", "humidity_pct"),
    ("window_open", "humidity_pct"),
]


@dataclass
class SmartHomeState:
    """Текущее состояние датчиков и актуаторов умного дома."""

    # Датчики (непрерывные и тревожные)
    temp_c: float = 21.5
    outdoor_temp_c: float = 5.0
    co2_ppm: float = 650.0
    humidity_pct: float = 42.0
    power_kw: float = 0.35
    presence: int = 1
    smoke_alarm: int = 0
    water_leak: int = 0

    # Актуаторы (исполнительные устройства)
    heater: int = 0
    ac: int = 0
    window_open: int = 0
    humidifier: int = 0
    light_living: int = 0
    light_bedroom: int = 0
    door_locked: int = 1
    valve_water: int = 1  # 1 = вода открыта, 0 = перекрыта

    def to_dict(self) -> dict[str, Any]:
        """Преобразует состояние в словарь."""
        return asdict(self)

    def copy(self) -> SmartHomeState:
        """Возвращает независимую копию состояния."""
        return SmartHomeState(**asdict(self))


@dataclass
class SmartHomeSimulator:
    """Физико-каузальный симулятор умного дома для тестирования и генерации логов."""

    state: SmartHomeState = field(default_factory=SmartHomeState)
    history: list[dict[str, Any]] = field(default_factory=list)

    def reset(self, **overrides: Any) -> SmartHomeState:
        """Сбрасывает состояние умного дома с опциональными переопределениями."""
        self.state = SmartHomeState(**overrides)
        self.history.clear()
        return self.state

    def apply_action(self, updates: dict[str, int]) -> SmartHomeState:
        """Применяет изменения актуаторов и пересчитывает физику среды на один шаг."""
        for key, value in updates.items():
            if hasattr(self.state, key):
                setattr(self.state, key, int(value))
        self.step()
        return self.state

    def step(self, noise_std: float = 0.05, rng: np.random.Generator | None = None) -> SmartHomeState:
        """Обновляет показания датчиков согласно структурным уравнениям среды."""
        gen = rng or np.random.default_rng()
        s = self.state

        # Тепловой баланс: окно снижает эффективность нагрева и охлаждения
        thermal_leak = 0.45 if s.window_open else 0.08
        heater_gain = (2.6 if not s.window_open else 0.45) * s.heater
        ac_cooling = (-2.4 if not s.window_open else -0.5) * s.ac
        target_temp = 20.5 + heater_gain + ac_cooling + thermal_leak * (s.outdoor_temp_c - 20.5)
        s.temp_c = float(np.round(0.65 * s.temp_c + 0.35 * target_temp + gen.normal(0, noise_std), 2))

        # CO2: присутствие повышает концентрацию, открытое окно проветривает
        co2_target = 420.0 + 480.0 * s.presence - 310.0 * s.window_open * s.presence
        s.co2_ppm = float(np.clip(np.round(0.6 * s.co2_ppm + 0.4 * co2_target + gen.normal(0, 8.0), 1), 380.0, 2500.0))

        # Влажность
        hum_target = 38.0 + 18.0 * s.humidifier - 7.0 * s.window_open
        s.humidity_pct = float(np.clip(np.round(0.7 * s.humidity_pct + 0.3 * hum_target + gen.normal(0, 0.5), 1), 15.0, 90.0))

        # Энергопотребление (кВт)
        base_kw = 0.18
        s.power_kw = float(
            np.round(
                base_kw
                + 1.85 * s.heater
                + 1.40 * s.ac
                + 0.12 * s.light_living
                + 0.08 * s.light_bedroom
                + 0.15 * s.humidifier
                + (0.55 * s.heater * s.window_open)  # дополнительный перерасход при открытом окне
                + abs(gen.normal(0, 0.02)),
                3,
            )
        )

        self.history.append(s.to_dict())
        return s

    @staticmethod
    def generate_observational_dataset(n_samples: int = 1500, seed: int = 42) -> pd.DataFrame:
        """Генерирует синтетический лог IoT из известной структурной каузальной модели (SCM).

        Учитывает конфаундер ``presence`` (присутствие человека влияет одновременно на свет,
        отопление, проветривание и уровень CO2), что делает задачу отличия причин от корреляций нетривиальной.
        """
        rng = np.random.default_rng(seed)

        presence = rng.binomial(1, 0.68, size=n_samples)
        outdoor_temp_c = rng.normal(7.0, 9.0, size=n_samples)

        # Вероятности включения устройств зависят от конфаундера presence и погоды
        p_light = np.where(presence == 1, 0.72, 0.08)
        light_living = rng.binomial(1, p_light)

        p_window = np.where(presence == 1, np.clip(0.15 + 0.02 * (outdoor_temp_c - 5.0), 0.05, 0.65), 0.05)
        window_open = rng.binomial(1, p_window)

        p_heater = np.where(
            presence == 1,
            np.clip(0.55 - 0.03 * outdoor_temp_c, 0.05, 0.85),
            0.08,
        )
        heater = rng.binomial(1, p_heater)

        # Кондиционер включается преимущественно в жару и когда не работает обогреватель
        p_ac = np.where(
            (presence == 1) & (heater == 0),
            np.clip(0.05 + 0.035 * (outdoor_temp_c - 15.0), 0.02, 0.80),
            0.01,
        )
        ac = rng.binomial(1, p_ac)

        humidifier = rng.binomial(1, np.where(presence == 1, 0.35, 0.05))

        # Структурные уравнения для наблюдаемых датчиков
        # Эффект обогревателя сильно падает при открытом окне (эффект взаимодействия)
        heater_effect = np.where(window_open == 1, 0.6, 3.4) * heater
        ac_effect = np.where(window_open == 1, -0.5, -3.0) * ac
        temp_c = (
            19.8
            + 0.18 * (outdoor_temp_c - 7.0)
            + heater_effect
            + ac_effect
            - 1.4 * window_open
            + rng.normal(0, 0.45, size=n_samples)
        )

        co2_ppm = (
            420.0
            + 460.0 * presence
            - 290.0 * window_open
            + rng.normal(0, 28.0, size=n_samples)
        )
        co2_ppm = np.clip(co2_ppm, 380.0, 2000.0)

        humidity_pct = (
            37.0
            + 16.5 * humidifier
            - 6.5 * window_open
            + rng.normal(0, 2.0, size=n_samples)
        )
        humidity_pct = np.clip(humidity_pct, 15.0, 90.0)

        power_kw = (
            0.20
            + 1.90 * heater
            + 1.45 * ac
            + 0.14 * light_living
            + 0.50 * heater * window_open
            + rng.normal(0, 0.05, size=n_samples)
        )

        return pd.DataFrame(
            {
                "presence": presence.astype(int),
                "outdoor_temp_c": np.round(outdoor_temp_c, 2),
                "light_living": light_living.astype(int),
                "window_open": window_open.astype(int),
                "heater": heater.astype(int),
                "ac": ac.astype(int),
                "humidifier": humidifier.astype(int),
                "temp_c": np.round(temp_c, 2),
                "co2_ppm": np.round(co2_ppm, 1),
                "humidity_pct": np.round(humidity_pct, 1),
                "power_kw": np.round(power_kw, 3),
            }
        )
