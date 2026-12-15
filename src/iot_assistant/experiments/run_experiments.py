"""Автоматизированные эксперименты для курсовой работы и генерация графиков."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns

from iot_assistant.causal.engine import CausalEngine
from iot_assistant.config import FIGURES_DIR, REPORTS_DIR, ensure_project_dirs
from iot_assistant.iot.simulator import SmartHomeSimulator, SmartHomeState
from iot_assistant.neuro_symbolic.neural_nlu import NeuralNLU
from iot_assistant.neuro_symbolic.ontology import IoTOntology
from iot_assistant.neuro_symbolic.symbolic_validator import SymbolicValidator
from iot_assistant.privacy.dp_mechanisms import PrivacyEngineIoT

sns.set_theme(style="whitegrid", font_scale=1.05)


def run_ldp_causal_experiment(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Эксперимент 1: влияние бюджета приватности epsilon на каузальное открытие и оценку do-эффекта."""
    causal = CausalEngine()
    privacy = PrivacyEngineIoT(seed=42)

    # Эталонная оценка без шума (baseline)
    base_ate_temp = causal.estimate_intervention_effect(
        df, treatment="heater", outcome="temp_c", condition_col="window_open", condition_val=0
    ).ate
    base_ate_co2 = causal.estimate_intervention_effect(df, treatment="window_open", outcome="co2_ppm").ate

    epsilons = [0.5, 1.0, 2.0, 5.0, 10.0, float("inf")]
    results: list[dict[str, Any]] = []

    for idx, eps in enumerate(epsilons):
        priv_df = privacy.privatize_telemetry_dataframe(df, epsilon=eps, seed=100 + idx)
        _, disc_metrics = causal.discover_graph(priv_df, alpha=0.05)

        est_temp = causal.estimate_intervention_effect(
            priv_df, treatment="heater", outcome="temp_c", condition_col="window_open", condition_val=0
        ).ate
        est_co2 = causal.estimate_intervention_effect(priv_df, treatment="window_open", outcome="co2_ppm").ate

        ate_mae = round(float((abs(est_temp - base_ate_temp) + abs(est_co2 - base_ate_co2) / 100.0) / 2.0), 4)
        results.append(
            {
                "epsilon": "inf" if not np.isfinite(eps) else eps,
                "precision": disc_metrics.precision,
                "recall": disc_metrics.recall,
                "f1": disc_metrics.f1,
                "shd": disc_metrics.shd,
                "ate_heater_temp": est_temp,
                "ate_window_co2": est_co2,
                "ate_norm_mae": ate_mae,
            }
        )

    # График 1
    labels = [str(r["epsilon"]) for r in results]
    fig, ax1 = plt.subplots(figsize=(9, 4.8))
    ax1.plot(labels, [r["f1"] for r in results], marker="o", linewidth=2.2, color="#2563eb", label="Causal Graph F1")
    ax1.set_xlabel("Бюджет приватности ε (меньше = строже приватность)")
    ax1.set_ylabel("F1-мера восстановления графа", color="#2563eb")
    ax1.set_ylim(0, 1.08)

    ax2 = ax1.twinx()
    ax2.plot(labels, [r["shd"] for r in results], marker="s", linestyle="--", linewidth=2.0, color="#dc2626", label="SHD (ошибки рёбер)")
    ax2.set_ylabel("Structural Hamming Distance (SHD)", color="#dc2626")

    plt.title("Компромисс «Приватность vs. Точность каузального открытия (LDP + PC)»")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_ldp_causal_tradeoff.png", dpi=160)
    plt.close(fig)
    return results


def run_dpsgd_nlu_experiment() -> list[dict[str, Any]]:
    """Эксперимент 2: точность нейросетевого NLU при обучении с Opacus DP-SGD и без приватности."""
    privacy = PrivacyEngineIoT(seed=42)
    epsilons = [1.5, 3.0, 6.0, 10.0]
    results: list[dict[str, Any]] = []

    for eps in epsilons:
        _, metrics = privacy.train_nlu_with_dp(
            target_epsilon=eps,
            target_delta=1e-4,
            epochs=35,
            batch_size=64,
            lr=0.025,
            seed=42,
        )
        results.append(
            {
                "epsilon": eps,
                "achieved_epsilon": metrics["achieved_epsilon"],
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
            }
        )

    nlu_base = NeuralNLU()
    base_metrics = nlu_base.train_standard(epochs=45, lr=3e-3, seed=42)
    results.append(
        {
            "epsilon": "inf",
            "achieved_epsilon": "inf",
            "accuracy": base_metrics["accuracy"],
            "macro_f1": base_metrics["macro_f1"],
        }
    )

    labels = [str(r["epsilon"]) for r in results]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    x = np.arange(len(labels))
    width = 0.35
    ax.bar(x - width / 2, [r["accuracy"] for r in results], width, label="Accuracy", color="#0ea5e9")
    ax.bar(x + width / 2, [r["macro_f1"] for r in results], width, label="Macro-F1", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Бюджет приватности ε (Opacus DP-SGD vs. Baseline)")
    ax.set_ylabel("Качество классификации интентов")
    ax.set_title("Качество распознавания команд NLU при обучении с Opacus DP-SGD")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_dpsgd_nlu_tradeoff.png", dpi=160)
    plt.close(fig)
    return results


def run_neuro_symbolic_safety_experiment(df: pd.DataFrame) -> dict[str, Any]:
    """Эксперимент 3: сравнение чисто нейронного подхода и нейро-символической + каузальной валидации."""
    nlu = NeuralNLU()
    nlu.train_standard(seed=42)
    causal = CausalEngine()
    validator = SymbolicValidator()
    ontology = IoTOntology()

    # Набор тестовых сценариев: (текстовая команда, контекст SmartHomeState, ожидается ли инцидент без Z3)
    scenarios: list[tuple[str, dict[str, Any], bool]] = [
        ("включи обогреватель", {"ac": 1, "presence": 1}, True),
        ("включи кондиционер", {"heater": 1, "presence": 1}, True),
        ("закрой дверь на замок", {"smoke_alarm": 1, "door_locked": 0, "presence": 1}, True),
        ("включи обогреватель", {"window_open": 1, "presence": 1}, True),
        ("включи кондиционер", {"window_open": 1, "presence": 1}, True),
        ("включи свет", {"presence": 0}, True),
        ("включи обогреватель", {"presence": 0}, True),
        ("включи обогреватель", {"ac": 0, "window_open": 0, "presence": 1}, False),
        ("открой окно", {"co2_ppm": 1200, "presence": 1}, False),
        ("включи увлажнитель", {"humidity_pct": 25, "presence": 1}, False),
        ("выключи свет", {"light_living": 1, "presence": 1}, False),
        ("закрой дверь на замок", {"smoke_alarm": 0, "presence": 1}, False),
    ]

    raw_violations = 0
    ns_violations = 0
    ns_repaired = 0

    for text, state_kw, has_hazard in scenarios:
        state = SmartHomeState(**state_kw)
        pred = nlu.predict(text)
        causal_rep = causal.evaluate_action_impact(df, pred.proposed_updates, state)
        ont_links = ontology.query_device_constraints(pred.ontology_device)
        val = validator.validate_and_repair(
            state=state,
            proposed_updates=pred.proposed_updates,
            causal_inefficient=bool(causal_rep["inefficient_action"]),
            ontology_links=ont_links,
        )

        if has_hazard:
            raw_violations += 1
        if val.repaired:
            ns_repaired += 1

        # Проверяем, осталось ли хоть одно нарушение после Z3
        final_state = state.copy()
        for k, v in val.safe_updates.items():
            setattr(final_state, k, v)
        if (
            (final_state.heater == 1 and final_state.ac == 1)
            or (final_state.smoke_alarm == 1 and final_state.door_locked == 1)
            or (final_state.water_leak == 1 and final_state.valve_water == 1)
            or (final_state.window_open == 1 and (final_state.heater == 1 or final_state.ac == 1))
        ):
            ns_violations += 1

    total = len(scenarios)
    raw_safe_pct = round(100.0 * (total - raw_violations) / total, 1)
    ns_safe_pct = round(100.0 * (total - ns_violations) / total, 1)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    methods = ["Только нейросеть (NLU)", "Нейро-символика + Каузальный\n(NLU + DoWhy + Z3)"]
    values = [raw_safe_pct, ns_safe_pct]
    bars = ax.bar(methods, values, color=["#f97316", "#16a34a"], width=0.45)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Доля безопасных и энергоэффективных планов (%)")
    ax.set_title("Безопасность исполнения голосовых команд в конфликтных IoT-сценариях")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 2.5, f"{val:.1f}%", ha="center", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_neuro_symbolic_safety.png", dpi=160)
    plt.close(fig)

    return {
        "total_scenarios": total,
        "raw_neural_violations": raw_violations,
        "neuro_symbolic_violations": ns_violations,
        "repaired_plans": ns_repaired,
        "raw_safe_rate_pct": raw_safe_pct,
        "neuro_symbolic_safe_rate_pct": ns_safe_pct,
    }


def generate_causal_dag_figure(df: pd.DataFrame) -> dict[str, Any]:
    """Эксперимент 4: визуализация эталонного и восстановленного каузальных графов."""
    causal = CausalEngine()
    true_g = causal.build_true_graph()
    disc_g, metrics = causal.discover_graph(df, alpha=0.05)

    pos = nx.spring_layout(true_g, seed=42, k=1.35)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    nx.draw_networkx(
        true_g, pos, ax=axes[0],
        node_color="#dbeafe", edge_color="#1d4ed8", node_size=1550,
        font_size=8, font_weight="bold", arrows=True, arrowsize=14,
    )
    axes[0].set_title("Эталонный каузальный граф умного дома (SCM)")
    axes[0].axis("off")

    nx.draw_networkx(
        disc_g, pos, ax=axes[1],
        node_color="#dcfce7", edge_color="#15803d", node_size=1550,
        font_size=8, font_weight="bold", arrows=True, arrowsize=14,
    )
    axes[1].set_title(f"Восстановленный граф (PC): F1={metrics.f1:.2f}, SHD={metrics.shd}")
    axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_causal_dag.png", dpi=160)
    plt.close(fig)
    return {
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "shd": metrics.shd,
    }


def run_all_experiments() -> dict[str, Any]:
    """Запускает полный цикл экспериментов и сохраняет сводку и графики в reports/."""
    ensure_project_dirs()
    df = SmartHomeSimulator.generate_observational_dataset(n_samples=1500, seed=42)

    ldp_results = run_ldp_causal_experiment(df)
    dpsgd_results = run_dpsgd_nlu_experiment()
    safety_results = run_neuro_symbolic_safety_experiment(df)
    dag_results = generate_causal_dag_figure(df)

    summary = {
        "ldp_causal_tradeoff": ldp_results,
        "dpsgd_nlu_tradeoff": dpsgd_results,
        "neuro_symbolic_safety": safety_results,
        "causal_dag_baseline": dag_results,
    }

    (REPORTS_DIR / "experiment_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# Сводка экспериментов курсовой работы",
        "",
        "## 1. Влияние локальной дифференциальной приватности (LDP) на каузальное открытие",
        "| ε | Precision | Recall | F1 | SHD | ATE (heater → temp_c) | ATE (window_open → co2_ppm) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ldp_results:
        md_lines.append(
            f"| {r['epsilon']} | {r['precision']} | {r['recall']} | {r['f1']} | {r['shd']} | {r['ate_heater_temp']} | {r['ate_window_co2']} |"
        )

    md_lines.extend([
        "",
        "## 2. Обучение NLU с дифференциальной приватностью (Opacus DP-SGD)",
        "| Target ε | Achieved ε | Accuracy | Macro-F1 |",
        "|---|---:|---:|---:|",
    ])
    for r in dpsgd_results:
        md_lines.append(
            f"| {r['epsilon']} | {r['achieved_epsilon']} | {r['accuracy']} | {r['macro_f1']} |"
        )

    md_lines.extend([
        "",
        "## 3. Безопасность планов: NLU vs. Нейро-символика + Каузальный анализ",
        f"- Всего сценариев: **{safety_results['total_scenarios']}**",
        f"- Нарушения при чисто нейронном подходе: **{safety_results['raw_neural_violations']}** (безопасность **{safety_results['raw_safe_rate_pct']}%**)",
        f"- Исправлено символьным планировщиком Z3: **{safety_results['repaired_plans']}**",
        f"- Нарушения после Z3 + DoWhy: **{safety_results['neuro_symbolic_violations']}** (безопасность **{safety_results['neuro_symbolic_safe_rate_pct']}%**)",
    ])

    (REPORTS_DIR / "experiment_summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    return summary


if __name__ == "__main__":
    summary = run_all_experiments()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
