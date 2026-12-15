"""Модуль каузального открытия (Causal Discovery) и каузального вывода (Causal Inference)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from iot_assistant.iot.simulator import TRUE_CAUSAL_EDGES, SmartHomeState


@dataclass
class DiscoveryMetrics:
    """Метрики качества восстановления каузального графа (по скелету и направленным ребрам)."""

    precision: float
    recall: float
    f1: float
    shd: int
    discovered_edges: list[tuple[str, str]]


@dataclass
class InterventionEstimate:
    """Результат оценки эффекта интервенции do(treatment = 1)."""

    treatment: str
    outcome: str
    ate: float
    naive_diff: float
    interpretation_ru: str


class CausalEngine:
    """Движок каузального анализа IoT на базе causal-learn, DoWhy и pgmpy."""

    CORE_NODES: tuple[str, ...] = (
        "presence",
        "outdoor_temp_c",
        "light_living",
        "window_open",
        "heater",
        "ac",
        "humidifier",
        "temp_c",
        "co2_ppm",
        "humidity_pct",
        "power_kw",
    )

    @staticmethod
    def build_true_graph() -> nx.DiGraph:
        """Возвращает эталонный каузальный DAG умного дома."""
        graph = nx.DiGraph()
        graph.add_nodes_from(CausalEngine.CORE_NODES)
        graph.add_edges_from(TRUE_CAUSAL_EDGES)
        return graph

    @staticmethod
    def to_gml(graph: nx.DiGraph) -> str:
        """Сериализует граф NetworkX в строку GML для DoWhy."""
        lines = ["graph [", "  directed 1"]
        node_ids = {node: idx for idx, node in enumerate(graph.nodes())}
        for node, idx in node_ids.items():
            lines.append(f'  node [ id {idx} label "{node}" ]')
        for src, dst in graph.edges():
            lines.append(f"  edge [ source {node_ids[src]} target {node_ids[dst]} ]")
        lines.append("]")
        return "\n".join(lines)

    def discover_graph(self, df: pd.DataFrame, alpha: float = 0.05) -> tuple[nx.DiGraph, DiscoveryMetrics]:
        """Восстанавливает каузальный граф по логам датчиков алгоритмом PC (causal-learn)."""
        from causallearn.search.ConstraintBased.PC import pc

        cols = [c for c in self.CORE_NODES if c in df.columns]
        sub = df[cols].dropna().astype(float)

        # Защита от вырожденных константных столбцов при сильном шуме/обрезке
        valid_cols = [c for c in cols if sub[c].std() > 1e-6]
        data_arr = sub[valid_cols].to_numpy()

        cg = pc(data_arr, alpha=alpha, indep_test="fisherz", show_progress=False)
        adj = cg.G.graph

        discovered = nx.DiGraph()
        discovered.add_nodes_from(cols)

        # Априорная иерархия IoT для ориентации неориентированных ребер PC:
        # 0: внешние/контекст -> 1: актуаторы -> 2: физические датчики
        tier = {
            "presence": 0,
            "outdoor_temp_c": 0,
            "light_living": 1,
            "window_open": 1,
            "heater": 1,
            "ac": 1,
            "humidifier": 1,
            "temp_c": 2,
            "co2_ppm": 2,
            "humidity_pct": 2,
            "power_kw": 2,
        }

        n = len(valid_cols)
        for i in range(n):
            for j in range(i + 1, n):
                u, v = valid_cols[i], valid_cols[j]
                a_ij, a_ji = adj[i, j], adj[j, i]
                if a_ij == -1 and a_ji == 1:
                    discovered.add_edge(u, v)
                elif a_ij == 1 and a_ji == -1:
                    discovered.add_edge(v, u)
                elif a_ij != 0 or a_ji != 0:
                    # Неориентированное или двунаправленное ребро ориентируем по физической иерархии
                    if tier.get(u, 1) <= tier.get(v, 1):
                        discovered.add_edge(u, v)
                    else:
                        discovered.add_edge(v, u)

        # Метрики относительно истинного графа (сравнение по неориентированному скелету и направленным ребрам)
        true_edges = {(u, v) for u, v in TRUE_CAUSAL_EDGES if u in cols and v in cols}
        pred_edges = set(discovered.edges())

        true_skeleton = {tuple(sorted((u, v))) for u, v in true_edges}
        pred_skeleton = {tuple(sorted((u, v))) for u, v in pred_edges}

        tp = len(true_skeleton & pred_skeleton)
        fp = len(pred_skeleton - true_skeleton)
        fn = len(true_skeleton - pred_skeleton)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        # Structural Hamming Distance на уровне ориентированных ребер
        shd = len(true_edges ^ pred_edges)

        metrics = DiscoveryMetrics(
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1=round(f1, 4),
            shd=int(shd),
            discovered_edges=sorted(pred_edges),
        )
        return discovered, metrics

    def estimate_intervention_effect(
        self,
        df: pd.DataFrame,
        treatment: str,
        outcome: str,
        condition_col: str | None = None,
        condition_val: int | None = None,
    ) -> InterventionEstimate:
        """Оценивает каузальный эффект интервенции do(treatment=1) на outcome через DoWhy."""
        from dowhy import CausalModel

        work_df = df.copy()
        if condition_col is not None and condition_val is not None and condition_col in work_df.columns:
            subset = work_df[work_df[condition_col] == condition_val]
            if len(subset) >= 40:
                work_df = subset

        true_graph = self.build_true_graph()
        gml = self.to_gml(true_graph)

        # Наивная корреляционная разница (без контроля конфаундеров)
        g1 = work_df.loc[work_df[treatment] == 1, outcome]
        g0 = work_df.loc[work_df[treatment] == 0, outcome]
        naive_diff = float(g1.mean() - g0.mean()) if len(g1) > 0 and len(g0) > 0 else 0.0

        try:
            model = CausalModel(
                data=work_df,
                treatment=treatment,
                outcome=outcome,
                graph=gml,
            )
            identified = model.identify_effect(proceed_when_unidentifiable=True)
            estimate = model.estimate_effect(
                identified,
                method_name="backdoor.linear_regression",
                test_significance=False,
            )
            ate = float(estimate.value)
        except Exception:
            ate = naive_diff

        interp = (
            f"Оценка DoWhy: do({treatment}=1) изменяет {outcome} в среднем на {ate:+.2f} "
            f"(наивная корреляционная разница без контроля конфаундеров: {naive_diff:+.2f})."
        )
        return InterventionEstimate(
            treatment=treatment,
            outcome=outcome,
            ate=round(ate, 3),
            naive_diff=round(naive_diff, 3),
            interpretation_ru=interp,
        )

    def estimate_discrete_do_probability(self, df: pd.DataFrame, treatment: str, outcome_high_col: str) -> float:
        """Вычисляет P(высокое значение | do(treatment=1)) с помощью дискретной байесовской сети (pgmpy)."""
        try:
            from pgmpy.models import DiscreteBayesianNetwork as BN
        except ImportError:
            from pgmpy.models import BayesianNetwork as BN
        from pgmpy.estimators import MaximumLikelihoodEstimator
        from pgmpy.inference import CausalInference

        disc = pd.DataFrame(
            {
                "presence": (df["presence"] > 0.5).astype(int),
                "window_open": (df["window_open"] > 0.5).astype(int),
                "heater": (df["heater"] > 0.5).astype(int),
                "ac": (df["ac"] > 0.5).astype(int),
                "high_temp": (df["temp_c"] >= 23.0).astype(int),
                "high_co2": (df["co2_ppm"] >= 900.0).astype(int),
                "high_power": (df["power_kw"] >= 2.0).astype(int),
            }
        )
        edges = [
            ("presence", "window_open"),
            ("presence", "heater"),
            ("presence", "ac"),
            ("presence", "high_co2"),
            ("window_open", "high_co2"),
            ("window_open", "high_temp"),
            ("heater", "high_temp"),
            ("ac", "high_temp"),
            ("heater", "high_power"),
            ("ac", "high_power"),
        ]
        bn = BN(edges)
        bn.fit(disc, estimator=MaximumLikelihoodEstimator)
        infer = CausalInference(bn)
        res = infer.query(variables=[outcome_high_col], do={treatment: 1}, show_progress=False)
        return float(round(res.values[1], 4))

    def evaluate_action_impact(
        self,
        df: pd.DataFrame,
        proposed_updates: dict[str, int],
        state: SmartHomeState,
    ) -> dict[str, Any]:
        """Анализирует каузальные последствия планируемого действия в текущем контексте."""
        insights: list[str] = []
        estimates: list[dict[str, Any]] = []
        inefficient_flag = False

        if proposed_updates.get("heater") == 1:
            est_temp = self.estimate_intervention_effect(
                df,
                treatment="heater",
                outcome="temp_c",
                condition_col="window_open",
                condition_val=state.window_open,
            )
            est_power = self.estimate_intervention_effect(df, treatment="heater", outcome="power_kw")
            estimates.append({"treatment": "heater", "outcome": "temp_c", "ate": est_temp.ate, "naive": est_temp.naive_diff})
            estimates.append({"treatment": "heater", "outcome": "power_kw", "ate": est_power.ate, "naive": est_power.naive_diff})

            if state.window_open == 1:
                inefficient_flag = True
                insights.append(
                    f"Каузальный прогноз: при открытом окне эффект обогревателя снижен до {est_temp.ate:+.2f} °C, "
                    f"при росте мощности на {est_power.ate:+.2f} кВт. Рекомендуется закрыть окно."
                )
            else:
                insights.append(
                    f"Каузальный прогноз: включение обогревателя повысит температуру на {est_temp.ate:+.2f} °C "
                    f"(расход +{est_power.ate:.2f} кВт)."
                )

        if proposed_updates.get("ac") == 1:
            est_temp = self.estimate_intervention_effect(
                df,
                treatment="ac",
                outcome="temp_c",
                condition_col="window_open",
                condition_val=state.window_open,
            )
            estimates.append({"treatment": "ac", "outcome": "temp_c", "ate": est_temp.ate, "naive": est_temp.naive_diff})
            if state.window_open == 1:
                inefficient_flag = True
                insights.append(
                    f"Каузальный прогноз: при открытом окне охлаждение даст лишь {est_temp.ate:+.2f} °C — лучше сначала закрыть окно."
                )
            else:
                insights.append(f"Каузальный прогноз: кондиционер снизит температуру на {est_temp.ate:+.2f} °C.")

        if proposed_updates.get("window_open") == 1:
            est_co2 = self.estimate_intervention_effect(df, treatment="window_open", outcome="co2_ppm")
            estimates.append({"treatment": "window_open", "outcome": "co2_ppm", "ate": est_co2.ate, "naive": est_co2.naive_diff})
            insights.append(f"Каузальный прогноз: открытие окна снизит CO2 примерно на {abs(est_co2.ate):.0f} ppm.")

        return {
            "estimates": estimates,
            "insights": insights,
            "inefficient_action": inefficient_flag,
        }

    def diagnose_anomaly(self, state: SmartHomeState) -> list[str]:
        """Каузальная диагностика первопричин дискомфорта или аварийного состояния."""
        causes: list[str] = []
        if state.smoke_alarm == 1:
            causes.append("Критическая причина: сработал датчик дыма — приоритет эвакуации (блокировка двери запрещена).")
        if state.water_leak == 1:
            causes.append("Аварийная причина: зафиксирована протечка воды — необходимо перекрыть вводной кран.")
        if state.co2_ppm >= 950:
            if state.window_open == 0 and state.presence == 1:
                causes.append(
                    f"Первопричина духоты (CO2 = {state.co2_ppm:.0f} ppm): в комнате присутствуют люди при закрытом окне."
                )
            else:
                causes.append(f"Повышенный уровень CO2 ({state.co2_ppm:.0f} ppm) требует проветривания.")
        if state.heater == 1 and state.window_open == 1:
            causes.append(
                f"Причина перерасхода энергии ({state.power_kw:.2f} кВт): одновременно включён обогреватель и открыто окно."
            )
        if state.heater == 1 and state.ac == 1:
            causes.append("Конфликт климатических актуаторов: одновременно работают обогреватель и кондиционер.")
        if state.temp_c < 18.5 and state.heater == 0:
            causes.append(f"Низкая температура ({state.temp_c:.1f} °C) при выключенном обогревателе.")
        if state.temp_c > 25.5 and state.ac == 0:
            causes.append(f"Высокая температура ({state.temp_c:.1f} °C) при выключенном кондиционере.")
        if not causes:
            causes.append("Существенных каузальных аномалий в IoT-среде не обнаружено, параметры в норме.")
        return causes
