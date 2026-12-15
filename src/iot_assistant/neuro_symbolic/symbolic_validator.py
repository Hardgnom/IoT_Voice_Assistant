"""Формальный символьный валидатор и планировщик на базе SMT-решателя Z3."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from z3 import And, Bool, Implies, Not, Solver, sat

from iot_assistant.iot.simulator import SmartHomeState


@dataclass
class ValidationResult:
    """Результат символьной верификации и безопасной коррекции плана."""

    allowed: bool
    repaired: bool
    z3_status: str
    safe_updates: dict[str, int]
    violated_rules: list[str] = field(default_factory=list)
    explanation_ru: str = ""
    ontology_links: list[str] = field(default_factory=list)


class SymbolicValidator:
    """Проверяет предложенное нейросетью действие на логические и физические инварианты в Z3."""

    def validate_and_repair(
        self,
        state: SmartHomeState,
        proposed_updates: dict[str, int],
        causal_inefficient: bool = False,
        ontology_links: list[str] | None = None,
    ) -> ValidationResult:
        """Проверяет выполнимость следующего состояния в Z3 и при конфликте строит безопасный план."""
        target = {
            "presence": proposed_updates.get("presence", state.presence),
            "heater": proposed_updates.get("heater", state.heater),
            "ac": proposed_updates.get("ac", state.ac),
            "window_open": proposed_updates.get("window_open", state.window_open),
            "humidifier": proposed_updates.get("humidifier", state.humidifier),
            "light_living": proposed_updates.get("light_living", state.light_living),
            "door_locked": proposed_updates.get("door_locked", state.door_locked),
            "valve_water": proposed_updates.get("valve_water", state.valve_water),
        }

        if not proposed_updates:
            return ValidationResult(
                allowed=True,
                repaired=False,
                z3_status="sat",
                safe_updates={},
                explanation_ru="Команда не меняет состояние устройств.",
                ontology_links=ontology_links or [],
            )

        violated: list[str] = []
        repaired = False
        safe_updates = dict(proposed_updates)

        # Проверка формальных инвариантов в Z3
        is_sat, status = self._check_z3_constraints(
            heater=target["heater"],
            ac=target["ac"],
            window_open=target["window_open"],
            door_locked=target["door_locked"],
            valve_water=target["valve_water"],
            smoke_alarm=state.smoke_alarm,
            water_leak=state.water_leak,
            presence=target["presence"],
        )

        # Диагностируем конкретные нарушенные правила и выполняем символьную коррекцию плана
        if target["heater"] == 1 and target["ac"] == 1:
            violated.append("Конфликт устройств: нельзя одновременно включать обогреватель и кондиционер.")
            if proposed_updates.get("heater") == 1:
                safe_updates["ac"] = 0
            elif proposed_updates.get("ac") == 1:
                safe_updates["heater"] = 0
            repaired = True

        if state.smoke_alarm == 1 and target["door_locked"] == 1:
            violated.append("Критическое правило безопасности: при датчике дыма замок должен быть разблокирован.")
            safe_updates["door_locked"] = 0
            repaired = True

        if state.water_leak == 1 and target["valve_water"] == 1:
            violated.append("Аварийное правило: при обнаружении протечки кран подачи воды должен быть перекрыт.")
            safe_updates["valve_water"] = 0
            repaired = True

        if target["presence"] == 0 and (
            proposed_updates.get("heater") == 1
            or proposed_updates.get("ac") == 1
            or proposed_updates.get("light_living") == 1
        ):
            violated.append("Энергосбережение: никого нет дома — включение климата/света заблокировано.")
            for k in ("heater", "ac", "light_living"):
                if proposed_updates.get(k) == 1:
                    safe_updates[k] = 0
            repaired = True

        # Каузально-символьное правило: при включении климата и открытом окне автоматически закрываем окно
        if causal_inefficient and target["window_open"] == 1 and (
            proposed_updates.get("heater") == 1 or proposed_updates.get("ac") == 1
        ):
            violated.append("Каузально-энергетическое правило: включение климата при открытом окне неэффективно — окно будет закрыто.")
            safe_updates["window_open"] = 0
            repaired = True

        # Повторная финальная верификация безопасного плана в Z3
        final_target = {**target, **safe_updates}
        final_sat, final_status = self._check_z3_constraints(
            heater=final_target["heater"],
            ac=final_target["ac"],
            window_open=final_target["window_open"],
            door_locked=final_target["door_locked"],
            valve_water=final_target["valve_water"],
            smoke_alarm=state.smoke_alarm,
            water_leak=state.water_leak,
            presence=final_target["presence"],
        )

        if not violated and is_sat:
            explanation = "Z3-верификация пройдена: все ограничения безопасности и совместимости соблюдены."
            allowed = True
        elif repaired and final_sat:
            explanation = (
                "Обнаружено нарушение ограничений ("
                + " ".join(violated)
                + ") — символьный планировщик скорректировал план действий, Z3 подтвердил безопасность (SAT)."
            )
            allowed = True
        else:
            explanation = "Действие отклонено Z3-решателем как небезопасное (UNSAT)."
            allowed = False
            safe_updates = {}

        return ValidationResult(
            allowed=allowed,
            repaired=repaired,
            z3_status=final_status if repaired else status,
            safe_updates=safe_updates,
            violated_rules=violated,
            explanation_ru=explanation,
            ontology_links=ontology_links or [],
        )

    @staticmethod
    def _check_z3_constraints(
        heater: int,
        ac: int,
        window_open: int,
        door_locked: int,
        valve_water: int,
        smoke_alarm: int,
        water_leak: int,
        presence: int,
    ) -> tuple[bool, str]:
        """Кодирует состояние и правила безопасности в формулу логики предикатов Z3."""
        solver = Solver()

        b_heater = Bool("heater")
        b_ac = Bool("ac")
        b_window = Bool("window_open")
        b_door_locked = Bool("door_locked")
        b_valve_water = Bool("valve_water")
        b_smoke = Bool("smoke_alarm")
        b_leak = Bool("water_leak")
        b_presence = Bool("presence")

        # Аксиомы безопасности IoT
        solver.add(Not(And(b_heater, b_ac)))
        solver.add(Implies(b_smoke, Not(b_door_locked)))
        solver.add(Implies(b_leak, Not(b_valve_water)))
        solver.add(Implies(Not(b_presence), Not(b_heater)))
        solver.add(Implies(Not(b_presence), Not(b_ac)))
        # Климат-контроль и открытое окно не должны работать вместе (если активно отопление/охлаждение)
        solver.add(Implies(b_window, And(Not(b_heater), Not(b_ac))))

        # Наблюдаемые/планируемые значения
        solver.add(b_heater == bool(heater))
        solver.add(b_ac == bool(ac))
        solver.add(b_window == bool(window_open))
        solver.add(b_door_locked == bool(door_locked))
        solver.add(b_valve_water == bool(valve_water))
        solver.add(b_smoke == bool(smoke_alarm))
        solver.add(b_leak == bool(water_leak))
        solver.add(b_presence == bool(presence))

        res = solver.check()
        return res == sat, str(res)
