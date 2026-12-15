"""RDF-онтология устройств, сенсоров и правил безопасности умного дома."""

from __future__ import annotations

from rdflib import Graph, Literal, Namespace, RDF, RDFS

IOT = Namespace("http://example.org/iot-ontology#")


class IoTOntology:
    """Знаниевая база (Knowledge Graph) для символьного слоя IoT-помощника."""

    def __init__(self) -> None:
        self.graph = Graph()
        self.graph.bind("iot", IOT)
        self._populate()

    def _populate(self) -> None:
        g = self.graph

        # Классы устройств и сенсоров
        devices = {
            "Heater": ("Обогреватель", "Temperature"),
            "AC": ("Кондиционер", "Temperature"),
            "Window": ("Окно", "CO2"),
            "Humidifier": ("Увлажнитель", "Humidity"),
            "DoorLock": ("Умный замок", "Security"),
            "WaterValve": ("Кран перекрытия воды", "WaterSafety"),
            "LightLiving": ("Свет в гостиной", "Illumination"),
        }
        for dev_id, (label, target_prop) in devices.items():
            node = IOT[dev_id]
            g.add((node, RDF.type, IOT.Actuator))
            g.add((node, RDFS.label, Literal(label, lang="ru")))
            g.add((node, IOT.affects, IOT[target_prop]))

        sensors = {
            "SmokeAlarm": "Датчик дыма",
            "WaterLeak": "Датчик протечки",
            "EnergyMeter": "Датчик энергопотребления",
            "PresenceSensor": "Датчик присутствия",
        }

        for sensor_id, label in sensors.items():
            node = IOT[sensor_id]
            g.add((node, RDF.type, IOT.Sensor))
            g.add((node, RDFS.label, Literal(label, lang="ru")))

        # Семантические конфликты и правила безопасности
        g.add((IOT.Heater, IOT.conflictsWith, IOT.AC))
        g.add((IOT.AC, IOT.conflictsWith, IOT.Heater))
        g.add((IOT.Heater, IOT.wastesEnergyWith, IOT.Window))
        g.add((IOT.AC, IOT.wastesEnergyWith, IOT.Window))
        g.add((IOT.SmokeAlarm, IOT.forbidsLocking, IOT.DoorLock))
        g.add((IOT.WaterLeak, IOT.requiresClosing, IOT.WaterValve))

    def query_device_constraints(self, device_name: str) -> list[str]:
        """Возвращает правила и зависимости для заданного устройства через SPARQL."""
        query = """
        PREFIX iot: <http://example.org/iot-ontology#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?rel ?target WHERE {
            iot:%s ?rel ?target .
            FILTER(?rel IN (iot:affects, iot:conflictsWith, iot:wastesEnergyWith))
        }
        """ % device_name
        results: list[str] = []
        for row in self.graph.query(query):
            rel = str(row.rel).split("#")[-1]
            target = str(row.target).split("#")[-1]
            results.append(f"{device_name} --{rel}--> {target}")
        return results

    def describe_rules(self) -> list[str]:
        """Возвращает текстовое описание всех ключевых онтологических ограничений."""
        return [
            "Heater conflictsWith AC (термический конфликт)",
            "Heater / AC wastesEnergyWith Window (утечка тепла/холода при открытом окне)",
            "SmokeAlarm forbidsLocking DoorLock (эвакуационное правило при дыме)",
            "WaterLeak requiresClosing WaterValve (защита от затопления при протечке)",
        ]
