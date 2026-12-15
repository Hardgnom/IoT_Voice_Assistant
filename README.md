# Голосовой помощник для IoT

**Тема курсовой работы:** *«Голосовой помощник для IoT» — нейро-символическое моделирование, каузальный вывод и дифференциальная приватность*.

## Архитектура проекта

* `src/iot_assistant/iot/simulator.py` — физико-каузальный симулятор умного дома (SCM) с датчиками (`temp_c`, `co2_ppm`, `humidity_pct`, `power_kw`, `presence`, `smoke_alarm`, `water_leak`) и актуаторами (`heater`, `ac`, `window_open`, `humidifier`, `light_living`, `door_locked`, `valve_water`).
* `src/iot_assistant/neuro_symbolic/neural_nlu.py` — нейросетевой классификатор русскоязычных голосовых команд на PyTorch (совместим с Opacus DP-SGD).
* `src/iot_assistant/neuro_symbolic/ontology.py` — RDF-онтология устройств, сенсоров и ограничений безопасности (`rdflib` + SPARQL).
* `src/iot_assistant/neuro_symbolic/symbolic_validator.py` — формальная верификация и автоматическая коррекция небезопасных/конфликтных планов в SMT-решателе `z3-solver`.
* `src/iot_assistant/causal/engine.py` — восстановление каузального графа алгоритмом PC (`causal-learn`), оценка интервенций $\text{do}(\text{action})$ (`dowhy` и `pgmpy`) и диагностика первопричин аномалий.
* `src/iot_assistant/privacy/dp_mechanisms.py` — локальная дифференциальная приватность (механизм Лапласа через `diffprivlib` и рандомизированный отклик) + обучение NLU с $(\varepsilon, \delta)$-приватностью (`opacus`).
* `src/iot_assistant/voice/asr_tts.py` — локальное распознавание русской речи (`faster-whisper`) и синтез ответов (`pyttsx3`).
* `src/iot_assistant/web/app.py` — локальный веб-интерфейс FastAPI с микрофоном, загрузкой аудио, панелью IoT и запуском экспериментов.
* `src/iot_assistant/experiments/run_experiments.py` — автоматические эксперименты и генерация графиков в `reports/figures/`.

## Запуск в PyCharm

1. Откройте папку `D:\IoT_Voice_Assistant` в **PyCharm** (`File → Open`).
2. Убедитесь, что интерпретатор проекта указывает на `D:\IoT_Voice_Assistant\.venv\Scripts\python.exe`.
3. Используйте готовые конфигурации запуска в верхней панели PyCharm:
   * **Run Web UI** (`main.py`) — запуск веб-интерфейса на `http://127.0.0.1:8000`
   * **Run Experiments** — расчёт таблиц и построение графиков в `reports/figures/`
   * **Run Tests** — прогон тестов `pytest`

## Запуск из терминала

```powershell
D:\IoT_Voice_Assistant\.venv\Scripts\python.exe main.py
```

После запуска откройте в браузере: `http://127.0.0.1:8000`
