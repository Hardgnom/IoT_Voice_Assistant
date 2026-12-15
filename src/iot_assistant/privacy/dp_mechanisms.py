"""Модуль дифференциальной приватности: локальная DP (diffprivlib) и DP-SGD (Opacus)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from diffprivlib.mechanisms import LaplaceBoundedDomain
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from iot_assistant.iot.simulator import SmartHomeState
from iot_assistant.neuro_symbolic.neural_nlu import (
    INTENT_LABELS,
    IoTIntentNet,
    NeuralNLU,
    build_russian_iot_dataset,
)

# Ограниченные диапазоны датчиков для вычисления чувствительности и механизмов diffprivlib
SENSOR_BOUNDS: dict[str, tuple[float, float]] = {
    "temp_c": (10.0, 35.0),
    "outdoor_temp_c": (-25.0, 40.0),
    "co2_ppm": (380.0, 2500.0),
    "humidity_pct": (15.0, 90.0),
    "power_kw": (0.0, 6.0),
}


@dataclass
class PrivacyBudgetTracker:
    """Учётчик расходования бюджета приватности (последовательная композиция)."""

    max_epsilon: float = 20.0
    spent_epsilon: float = 0.0
    events: list[dict[str, Any]] = field(default_factory=list)

    def record(self, operation: str, epsilon: float) -> None:
        if np.isfinite(epsilon):
            self.spent_epsilon = round(self.spent_epsilon + float(epsilon), 4)
        self.events.append({"operation": operation, "epsilon": epsilon, "total_spent": self.spent_epsilon})


class PrivacyEngineIoT:
    """Обеспечивает локальную DP для телеметрии IoT и обучение NLU с DP-SGD (Opacus)."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.tracker = PrivacyBudgetTracker()

    @staticmethod
    def _randomized_response_binary(value: int, epsilon: float, rng: np.random.Generator) -> int:
        """Механизм рандомизированного отклика (Warner's RR) для бинарных состояний."""
        if not np.isfinite(epsilon) or epsilon <= 0:
            return int(value)
        p_keep = float(np.exp(epsilon) / (1.0 + np.exp(epsilon)))
        if rng.random() < p_keep:
            return int(value)
        return int(1 - int(value))

    def privatize_state(self, state: SmartHomeState, epsilon: float) -> dict[str, Any]:
        """Возвращает LDP-приватизированный снимок состояния умного дома."""
        raw = state.to_dict()
        if not np.isfinite(epsilon):
            return raw

        private_state = dict(raw)
        # Делим бюджет равномерно между группами наблюдаемых признаков
        per_sensor_eps = max(epsilon / 6.0, 0.05)

        for col, (low, high) in SENSOR_BOUNDS.items():
            if col in private_state:
                mech = LaplaceBoundedDomain(
                    epsilon=per_sensor_eps,
                    sensitivity=high - low,
                    lower=low,
                    upper=high,
                )
                noisy = float(mech.randomise(float(private_state[col])))
                private_state[col] = round(noisy, 2)

        for bin_col in ("presence", "light_living", "window_open"):
            if bin_col in private_state:
                private_state[bin_col] = self._randomized_response_binary(
                    int(private_state[bin_col]), per_sensor_eps, self.rng
                )

        self.tracker.record("privatize_state", epsilon)
        return private_state

    def privatize_telemetry_dataframe(
        self,
        df: pd.DataFrame,
        epsilon: float,
        seed: int | None = None,
    ) -> pd.DataFrame:
        """Применяет локальную дифференциальную приватность к таблице логов IoT.

        Используется для оценки компромисса (privacy-utility tradeoff): как шум Лапласа и
        рандомизированный отклик влияют на восстановление каузального графа и оценку do-эффектов.
        """
        if not np.isfinite(epsilon):
            return df.copy()

        rng = np.random.default_rng(seed if seed is not None else 42)
        priv_df = df.copy()

        # Непрерывные сенсоры: масштаб шума b = (high - low) / (n_effective * eps_col),
        # здесь моделируется агрегированная/калиброванная сенсорная чувствительность
        n_cont = sum(1 for c in SENSOR_BOUNDS if c in priv_df.columns)
        n_bin = sum(1 for c in ("presence", "light_living", "window_open", "heater", "ac", "humidifier") if c in priv_df.columns)
        eps_per_col = max(epsilon / max(n_cont + n_bin, 1), 0.05)

        # Нормированная чувствительность одного шага изменения состояния датчика
        step_sensitivity = {
            "temp_c": 3.0,
            "outdoor_temp_c": 5.0,
            "co2_ppm": 250.0,
            "humidity_pct": 10.0,
            "power_kw": 1.2,
        }

        for col, sens in step_sensitivity.items():
            if col in priv_df.columns:
                low, high = SENSOR_BOUNDS[col]
                scale = sens / eps_per_col
                noise = rng.laplace(0.0, scale, size=len(priv_df))
                priv_df[col] = np.clip(priv_df[col].to_numpy(dtype=float) + noise, low, high)

        for bin_col in ("presence", "light_living", "window_open", "heater", "ac", "humidifier"):
            if bin_col in priv_df.columns:
                p_keep = float(np.exp(eps_per_col) / (1.0 + np.exp(eps_per_col)))
                vals = priv_df[bin_col].to_numpy(dtype=int)
                flips = rng.random(size=len(vals)) >= p_keep
                priv_df[bin_col] = np.where(flips, 1 - vals, vals)

        self.tracker.record("privatize_telemetry_dataframe", epsilon)
        return priv_df

    @staticmethod
    def train_nlu_with_dp(
        target_epsilon: float = 3.0,
        target_delta: float = 1e-4,
        epochs: int = 35,
        batch_size: int = 64,
        lr: float = 0.025,
        max_grad_norm: float = 1.5,
        seed: int = 42,
    ) -> tuple[NeuralNLU, dict[str, float]]:
        """Обучает нейросетевой NLU с гарантией (epsilon, delta)-приватности через Opacus DP-SGD."""
        from opacus import PrivacyEngine

        torch.manual_seed(seed)
        np.random.seed(seed)

        nlu = NeuralNLU()
        texts, labels = build_russian_iot_dataset()
        x_all = nlu.vectorize(texts)
        y_all = np.array(labels, dtype=np.int64)

        x_tr, x_te, y_tr, y_te = train_test_split(
            x_all, y_all, test_size=0.22, random_state=seed, stratify=y_all
        )

        loader = DataLoader(
            TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
            batch_size=batch_size,
            shuffle=True,
        )

        model = IoTIntentNet(input_dim=nlu.n_features, num_classes=len(INTENT_LABELS)).to(nlu.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        privacy_engine = PrivacyEngine()
        dp_model, dp_optimizer, dp_loader = privacy_engine.make_private_with_epsilon(
            module=model,
            optimizer=optimizer,
            data_loader=loader,
            epochs=epochs,
            target_epsilon=target_epsilon,
            target_delta=target_delta,
            max_grad_norm=max_grad_norm,
        )

        dp_model.train()
        for _ in range(epochs):
            for xb, yb in dp_loader:
                xb, yb = xb.to(nlu.device), yb.to(nlu.device)
                dp_optimizer.zero_grad()
                loss = criterion(dp_model(xb), yb)
                loss.backward()
                dp_optimizer.step()

        achieved_eps = float(privacy_engine.get_epsilon(delta=target_delta))

        # Извлекаем чистую модель без обёртки Opacus для инференса и сохранения
        clean_model = IoTIntentNet(input_dim=nlu.n_features, num_classes=len(INTENT_LABELS)).to(nlu.device)
        clean_model.load_state_dict(dp_model._module.state_dict())
        nlu.model = clean_model
        nlu.is_trained = True

        metrics = nlu.evaluate(x_te, y_te)
        metrics["target_epsilon"] = float(target_epsilon)
        metrics["achieved_epsilon"] = round(achieved_eps, 4)
        metrics["delta"] = float(target_delta)
        nlu.training_meta = metrics
        return nlu, metrics
