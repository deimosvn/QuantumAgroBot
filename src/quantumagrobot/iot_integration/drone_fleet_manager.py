"""
Gestor de flota de drones para cobertura de campos grandes.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from loguru import logger


class DroneStatus(Enum):
    IDLE = auto()
    FLYING = auto()
    CHARGING = auto()
    MAINTENANCE = auto()
    ERROR = auto()


@dataclass
class DroneUnit:
    """Unidad de dron individual en la flota."""
    drone_id: str
    model: str
    status: DroneStatus = DroneStatus.IDLE
    battery_pct: float = 100.0
    current_lat: float = 0.0
    current_lon: float = 0.0
    flight_hours: float = 0.0


class DroneFleetManager:
    """
    Gestor de flota de drones para operaciones agrícolas.

    Coordina múltiples drones para cubrir campos extensos,
    asignando misiones y gestionando carga de baterías.

    Example:
        >>> fleet = DroneFleetManager()
        >>> fleet.register_drone("drone_01", "DJI M300 RTK")
        >>> fleet.assign_mission("drone_01", mission_id="scan_norte")
    """

    def __init__(self) -> None:
        self._fleet: dict[str, DroneUnit] = {}
        logger.info("DroneFleetManager inicializado")

    def register_drone(self, drone_id: str, model: str) -> DroneUnit:
        """Registra un nuevo dron en la flota."""
        drone = DroneUnit(drone_id=drone_id, model=model)
        self._fleet[drone_id] = drone
        logger.info("Dron registrado: {} ({})", drone_id, model)
        return drone

    def get_available_drones(self) -> list[DroneUnit]:
        """Lista drones disponibles para misión."""
        return [d for d in self._fleet.values() if d.status == DroneStatus.IDLE and d.battery_pct > 20]

    def assign_mission(self, drone_id: str, mission_id: str) -> bool:
        """Asigna misión a un dron."""
        drone = self._fleet.get(drone_id)
        if drone is None or drone.status != DroneStatus.IDLE:
            return False
        drone.status = DroneStatus.FLYING
        logger.info("Misión {} asignada a {}", mission_id, drone_id)
        return True

    def update_telemetry(
        self, drone_id: str, lat: float, lon: float, battery: float
    ) -> None:
        """Actualiza telemetría de un dron."""
        drone = self._fleet.get(drone_id)
        if drone:
            drone.current_lat = lat
            drone.current_lon = lon
            drone.battery_pct = battery

    @property
    def fleet_size(self) -> int:
        return len(self._fleet)
