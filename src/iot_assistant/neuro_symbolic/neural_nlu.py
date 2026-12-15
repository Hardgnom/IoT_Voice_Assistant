"""Нейросетевой NLU-классификатор голосовых команд на PyTorch (совместим с Opacus DP-SGD)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

# Список интентов умного дома и отображение в целевые изменения актуаторов
INTENT_LABELS: list[str] = [
    "turn_on_heater",
    "turn_off_heater",
    "turn_on_ac",
    "turn_off_ac",
    "open_window",
    "close_window",
    "turn_on_light",
    "turn_off_light",
    "turn_on_humidifier",
    "lock_door",
    "unlock_door",
    "leave_home",
    "return_home",
    "diagnose_problem",
    "turn_off_humidifier",
    "close_water",
    "open_water",
    "check_energy",
    "check_smoke",
    "check_water_leak",
    "check_presence",
]

INTENT_TO_UPDATES: dict[str, dict[str, int]] = {
    "turn_on_heater": {"heater": 1},
    "turn_off_heater": {"heater": 0},
    "turn_on_ac": {"ac": 1},
    "turn_off_ac": {"ac": 0},
    "open_window": {"window_open": 1},
    "close_window": {"window_open": 0},
    "turn_on_light": {"light_living": 1},
    "turn_off_light": {"light_living": 0},
    "turn_on_humidifier": {"humidifier": 1},
    "lock_door": {"door_locked": 1},
    "unlock_door": {"door_locked": 0},
    "leave_home": {
        "presence": 0,
        "heater": 0,
        "ac": 0,
        "window_open": 0,
        "humidifier": 0,
        "light_living": 0,
        "light_bedroom": 0,
        "door_locked": 1,
    },
    "return_home": {
        "presence": 1,
        "door_locked": 0,
        "light_living": 1,
    },
    "diagnose_problem": {},
"turn_off_humidifier": {
        "humidifier": 0
    },
    "close_water": {
        "valve_water": 0
    },
    "open_water": {
        "valve_water": 1
    },
    "check_energy": {},
    "check_smoke": {},
    "check_water_leak": {},
    "check_presence": {},
}

INTENT_TO_ONTOLOGY_DEVICE: dict[str, str] = {
    "turn_on_heater": "Heater",
    "turn_off_heater": "Heater",
    "turn_on_ac": "AC",
    "turn_off_ac": "AC",
    "open_window": "Window",
    "close_window": "Window",
    "turn_on_light": "LightLiving",
    "turn_off_light": "LightLiving",
    "turn_on_humidifier": "Humidifier",
    "lock_door": "DoorLock",
    "unlock_door": "DoorLock",
    "leave_home": "DoorLock",
    "return_home": "DoorLock",
    "diagnose_problem": "Heater",
"turn_off_humidifier": "Humidifier",
    "close_water": "WaterValve",
    "open_water": "WaterValve",
    "check_energy": "EnergyMeter",
    "check_smoke": "SmokeAlarm",
    "check_water_leak": "WaterLeak",
    "check_presence": "PresenceSensor",
}


def build_russian_iot_dataset() -> tuple[list[str], list[int]]:
    """Формирует размеченный корпус русскоязычных голосовых команд для IoT (~790 фраз)."""
    samples_by_intent: dict[str, list[str]] = {
        "turn_on_heater": [
            "включи обогреватель", "запусти обогрев", "что то холодно стало", "мне зябко сделай теплее",
            "подними температуру в комнате", "вруби тепло", "включи отопление",
            "дома прохладно включи батарею", "нагрей гостиную", "стало морозно добавь тепла",
            "хочу чтобы стало теплее", "запусти нагрев воздуха", "активируй обогреватель",
            "очень холодно включи тепло", "сделай в комнате потеплее", "нужен обогрев помещения",
            "включи грелку", "добавь отопления", "подтопи комнату", "включи теплый режим",
            "температура низкая включи нагрев", "погрей комнату",
        ],
        "turn_off_heater": [
            "выключи обогреватель", "отключи обогрев", "хватит греть", "останови отопление",
            "убери нагрев", "слишком тепло выключи батарею", "деактивируй обогреватель",
            "погаси обогреватель", "выруби тепло", "хватит топить комнату", "отключи нагрев",
            "прекрати греть помещение", "убери отопление", "обогрев больше не нужен",
            "останови обогреватель", "выключи грелку", "не надо больше греть", "отруби обогреватель",
            "сбрось обогрев", "перестань нагревать воздух", "можно выключить отопление", "выключи теплый режим",
        ],
        "turn_on_ac": [
            "включи кондиционер", "запусти охлаждение", "жарко стало включи кондей", "остуди комнату",
            "сделай прохладнее", "понизь температуру в помещении", "включи кондер", "очень жарко остуди воздух",
            "активируй кондиционер", "вруби прохладу", "пожалей нас от жары включи кондиционер",
            "нужно охладить гостиную", "поставь охлаждение", "включи сплит систему", "стало жарко включи холод",
            "запусти климат на охлаждение", "хочу прохлады включи кондей", "охлади комнату",
            "жара невыносимая включи кондиционер", "сделай воздух холоднее", "включи обдув холодом", "добавь прохлады",
        ],
        "turn_off_ac": [
            "выключи кондиционер", "отключи охлаждение", "выруби кондей", "хватит охлаждать",
            "останови сплит систему", "отключи кондер", "слишком холодно от кондиционера выключи его",
            "деактивируй кондиционер", "прекрати остужать комнату", "убери прохладу", "кондиционер больше не нужен",
            "выключи холод", "останови охлаждение", "выключи климат контроль", "погаси кондей",
            "отруби кондиционер", "не дуй холодным воздухом", "перестань охлаждать", "выключи обдув",
            "можно отключить кондер", "выключи режим охлаждения", "отключи сплит",
        ],
        "open_window": [
            "открой окно", "проветри комнату", "душно открой форточку", "впусти свежий воздух",
            "тяжело дышать проветри помещение", "распахни окно", "нужно проветривание", "сделай приток воздуха",
            "здесь слишком душно открой окно", "высокий уровень углекислого газа открой окно",
            "проветри гостиную", "приоткрой створку окна", "дай свежего воздуха",
            "надо проветрить", "отвори окно", "пусти кислород в комнату", "затхлый воздух открой окно",
            "организуй проветривание", "открой раму", "выпусти спертый воздух", "проветривай", "открой окна",
        ],
        "close_window": [
            "закрой окно", "захлопни форточку", "дует с улицы закрой окно", "прекрати проветривание",
            "убери сквозняк закрой окно", "запри окно", "хватит проветривать", "прикрой створку",
            "снаружи холодно закрой окно", "удержи тепло закрой форточку",
            "останови приток холодного воздуха", "закрой все окна", "сквозит закрой окно",
            "затвори окно", "закрой раму", "на улице шумно закрой окно", "убери открытое окно",
            "закончи проветривание", "закрой створку", "окно надо закрыть", "перекрой доступ с улицы", "закрой форточку",
        ],
        "turn_on_light": [
            "включи свет", "зажги лампу", "темно стало включи освещение", "дай свет в гостиной",
            "вруби свет", "сделай поярче в комнате", "включи люстру", "освети гостиную",
            "ничего не видно включи свет", "активируй освещение", "зажги свет",
            "подсвети комнату", "включи верхний свет", "хочу светлее", "включи светильник",
            "подай свет в зал", "слишком темно дай свет", "включи лампочку", "запусти освещение",
            "сделай светло", "включи свет в комнате", "освети помещение","включи весь свет",
            "зажги все лампы",
            "освети весь дом",
        ],
        "turn_off_light": [
            "выключи свет", "погаси лампу", "отключи освещение", "убери свет в гостиной",
            "потуши люстру", "выруби свет", "свет больше не нужен", "сделай темно",
            "спать пора выключи свет", "погаси освещение", "отключи светильник",
            "выключи верхний свет", "погаси свет в комнате", "отруби лампочку", "темный режим выключи свет",
            "выключи люстру", "не нужен свет", "отключи лампу", "затуши свет",
            "убери освещение", "выключи свет в зале", "прекрати освещение","выключи весь свет",
            "погаси все лампы",
            "выключи освещение во всем доме",
        ],
        "turn_on_humidifier": [
            "включи увлажнитель", "воздух слишком сухой", "повысь влажность в комнате", "увлажни воздух",
            "запусти увлажнитель воздуха", "сухо дышать включи пар", "добавь влажности",
            "активируй увлажнение", "низкая влажность включи прибор", "сделай воздух влажнее",
            "вруби увлажнитель", "очень сухой воздух", "нужно увлажнить гостиную",
            "включи распылитель влаги", "запусти мойку воздуха", "пересушенный воздух увлажни",
            "подними влажность", "включи туман в увлажнителе", "хочу нормальную влажность",
            "запусти парогенератор", "включи увлажнение", "добавь пара в комнату",
        ],
        "lock_door": [
            "закрой дверь на замок", "заблокируй входную дверь", "поставь дверь на охрану", "запри замок",
            "защелкни умный замок", "закрой входной замок", "активируй блокировку двери",
            "запри входную дверь", "заблокируй доступ через дверь", "запри дверь",
            "переведи замок в закрытый режим", "уходим из дома запри дверь", "заблокируй замок",
            "закрой дверь на засов", "проверь и запри дверь", "включи дверной замок",
            "зафиксируй дверь в закрытом положении", "закрой замок на ночь", "охрана закрой дверь",
            "обезопась вход запри дверь", "закрой входную дверь на ключ", "поставь замок в положение закрыто",
        ],
        "unlock_door": [
            "открой дверь", "разблокируй входную дверь", "сними замок", "отпри дверь",
            "отключи блокировку двери", "открой умный замок", "впусти гостей открой дверь",
            "разблокируй дверь", "сними охрану с двери", "открой входной замок",
            "переведи замок в открытый режим", "разблокируй выход", "отпри замок",
            "дай доступ через дверь", "отключи дверной замок", "сними блокировку с входа",
            "открой входную дверь", "выпусти нас разблокируй дверь", "отщелкни замок",
            "разблокируй вход", "открой замок на двери", "сделай дверь открытой",
        ],
        "leave_home": [
            "я ухожу из дома", "мы уходим из дома", "выхожу из квартиры", "дома никого нет",
            "ставь дом на охрану", "включи режим отсутствия", "выключи все и запри дверь",
            "я ушел на работу", "мы уехали", "покидаю квартиру", "я пошел гулять",
            "переведи квартиру в режим никого нет", "активируй режим ухода", "закрывай дом мы ушли",
            "ухожу на учебу", "оставляю дом пустым", "выруби все приборы я выхожу",
            "никого не осталось дома", "пока я по делам", "включи охрану и выключи свет я ухожу",
            "я вышла из дома", "сценарий ухода из дома",
        ],
        "return_home": [
            "я вернулся домой", "я дома", "мы пришли домой", "я зашел в квартиру",
            "сними дом с охраны", "включи режим присутствия", "я вернулась",
            "мы вернулись домой", "привет я пришел", "я уже дома", "добрался до квартиры",
            "включи приветственный свет я дома", "выключи режим отсутствия", "вернулся с работы",
            "пришел с учебы", "я на месте дома", "мы зашли домой", "активируй режим я дома",
            "встречай я вернулся", "ура мы дома", "вернулись с прогулки", "сценарий возвращения домой",
        ],
        "diagnose_problem": [
            "почему душно и жарко", "что происходит в доме", "проверь состояние датчиков",
            "какая сейчас обстановка в комнате", "почему выросло энергопотребление",
            "диагностируй проблемы умного дома", "отчет по состоянию квартиры", "в чем причина дискомфорта",
            "почему так много тратится электричества", "скажи статус устройств и сенсоров",
            "почему не работает обогрев нормально", "проанализируй причины аномалии",
            "расскажи про температуру и воздух", "какие есть конфликты или ошибки",
            "проверь безопасность в доме", "почему сработала тревога", "сводка по умному дому",
            "найди первопричину проблемы", "что не так с климатом", "покажи диагностику среды",
            "какое сейчас состояние сенсоров", "объясни что творится с воздухом",
        ],
        "turn_off_humidifier": [
            "выключи увлажнитель",
            "отключи увлажнение",
            "останови увлажнитель воздуха",
            "хватит увлажнять комнату",
            "выключи прибор для увлажнения",
        ],

        "close_water": [
            "перекрой воду",
            "закрой водяной клапан",
            "останови подачу воды",
            "отключи водоснабжение",
            "перекрой воду в доме",
        ],

        "open_water": [
            "восстанови подачу воды",
            "открой водяной клапан",
            "включи водоснабжение",
            "возобнови подачу воды",
            "открой воду в доме",
        ],

        "check_energy": [
            "сколько энергии потребляет дом",
            "покажи энергопотребление",
            "сколько электричества расходуется",
            "проверь расход электроэнергии",
            "какая сейчас мощность потребления",
        ],

        "check_smoke": [
            "проверь наличие дыма",
            "есть ли дым в доме",
            "проверь пожарную безопасность",
            "сработал ли датчик дыма",
            "проверь пожарную тревогу",
        ],

        "check_water_leak": [
            "проверь протечки воды",
            "есть ли утечка воды",
            "проверь датчик протечки",
            "обнаружена ли вода на полу",
            "проверь водяную безопасность",
        ],

        "check_presence": [
            "кто-нибудь есть дома",
            "проверь присутствие людей",
            "есть ли кто-то дома",
            "проверь датчик присутствия",
            "обнаружено ли движение",
        ],
    }

    wrappers = [
        "{}",
        "пожалуйста {}",
        "умный дом {}",
    ]

    texts: list[str] = []
    labels: list[int] = []
    for idx, intent in enumerate(INTENT_LABELS):
        for phrase in samples_by_intent[intent]:
            for w in wrappers:
                texts.append(w.format(phrase))
                labels.append(idx)
    return texts, labels


class IoTIntentNet(nn.Module):
    """Компактная нейросеть для классификации интентов (без BatchNorm, оптимизирована под Opacus DP-SGD)."""

    def __init__(self, input_dim: int = 256, num_classes: int = len(INTENT_LABELS)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.Tanh(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class NLUPrediction:
    """Результат распознавания намерения голосовой команды."""

    intent: str
    confidence: float
    proposed_updates: dict[str, int]
    ontology_device: str
    top_k: list[tuple[str, float]]


class NeuralNLU:
    """Обёртка для обучения, сохранения и инференса нейросетевого NLU-классификатора."""

    def __init__(self, n_features: int = 256, device: str | None = None) -> None:
        self.n_features = n_features
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.vectorizer = HashingVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            n_features=n_features,
            norm="l2",
            alternate_sign=False,
        )
        self.model = IoTIntentNet(input_dim=n_features, num_classes=len(INTENT_LABELS)).to(self.device)
        self.is_trained = False
        self.training_meta: dict[str, Any] = {}

    def vectorize(self, texts: list[str]) -> np.ndarray:
        """Кодирует список русскоязычных фраз в плотные векторы символьных n-грамм."""
        cleaned = [t.lower().strip().replace("ё", "е") for t in texts]
        return self.vectorizer.transform(cleaned).toarray().astype(np.float32)

    def train_standard(
        self,
        epochs: int = 45,
        lr: float = 5e-3,
        batch_size: int = 32,
        seed: int = 42,
    ) -> dict[str, float]:
        """Обучает NLU без дифференциальной приватности (baseline epsilon = inf)."""
        torch.manual_seed(seed)
        texts, labels = build_russian_iot_dataset()
        x_all = self.vectorize(texts)
        y_all = np.array(labels, dtype=np.int64)

        x_tr, x_te, y_tr, y_te = train_test_split(
            x_all, y_all, test_size=0.22, random_state=seed, stratify=y_all
        )

        loader = DataLoader(
            TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
            batch_size=batch_size,
            shuffle=True,
        )

        self.model = IoTIntentNet(input_dim=self.n_features, num_classes=len(INTENT_LABELS)).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        self.model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.model(xb), yb)
                loss.backward()
                optimizer.step()

        metrics = self.evaluate(x_te, y_te)
        metrics["epsilon"] = float("inf")
        self.is_trained = True
        self.training_meta = metrics
        return metrics

    def evaluate(self, x_test: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
        """Вычисляет accuracy и macro-F1 на тестовой выборке."""
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.from_numpy(x_test).to(self.device))
            preds = logits.argmax(dim=-1).cpu().numpy()
        return {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "macro_f1": round(float(f1_score(y_test, preds, average="macro")), 4),
        }

    def predict(self, text: str, top_k: int = 3) -> NLUPrediction:
        """Предсказывает интент и целевые изменения IoT-актуаторов для фразы пользователя."""
        if not self.is_trained:
            self.train_standard()

        vec = self.vectorize([text])
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.from_numpy(vec).to(self.device))
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        order = np.argsort(probs)[::-1]
        best_idx = int(order[0])
        best_intent = INTENT_LABELS[best_idx]
        top_items = [(INTENT_LABELS[int(i)], round(float(probs[int(i)]), 4)) for i in order[:top_k]]

        return NLUPrediction(
            intent=best_intent,
            confidence=round(float(probs[best_idx]), 4),
            proposed_updates=dict(INTENT_TO_UPDATES[best_intent]),
            ontology_device=INTENT_TO_ONTOLOGY_DEVICE[best_intent],
            top_k=top_items,
        )

    def save(self, path: Path) -> None:
        """Сохраняет веса модели и метаданные обучения."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "n_features": self.n_features,
                "training_meta": self.training_meta,
            },
            path,
        )

    def load(self, path: Path) -> bool:
        """Загружает сохранённую модель, если файл существует."""
        if not path.exists():
            return False
        payload = torch.load(path, map_location=self.device, weights_only=False)
        try:
            self.n_features = int(payload.get("n_features", self.n_features))
            self.vectorizer = HashingVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 4),
                n_features=self.n_features,
                norm="l2",
                alternate_sign=False,
            )
            self.model = IoTIntentNet(input_dim=self.n_features, num_classes=len(INTENT_LABELS)).to(self.device)
            self.model.load_state_dict(payload["state_dict"])
        except RuntimeError:
            return False
        self.training_meta = payload.get("training_meta", {})
        self.is_trained = True
        return True
