"""
Ejecutor de misiones de vuelo con captura integrada.

Orquesta: flight planner + camera manager + safety monitor
para ejecutar misiones autónomas de escaneo.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

from dataclasses import dataclass
from loguru import logger


@dataclass
class MissionStatus:
    """Estado de ejecución de misión."""
    mission_id: str
    status: str               # "planning", "executing", "completed", "aborted"
    waypoints_total: int
    waypoints_completed: int
    captures_taken: int
    elapsed_time_min: float
    battery_remaining_pct: float


class MissionExecutor:
    """
    Ejecutor de misiones autónomas de escaneo agrícola.

    Coordina la planificación de vuelo, captura de sensores,
    monitoreo de seguridad y almacenamiento de datos.

    Example:
        >>> executor = MissionExecutor()
        >>> executor.execute_scan(field_id="campo_norte", altitude_m=30)
    """

    def __init__(self) -> None:
        self._current_mission: MissionStatus | None = None
        logger.info("MissionExecutor inicializado")

    def execute_scan(
        self,
        field_id: str,
        altitude_m: float = 30.0,
        field_polygon: list[tuple[float, float]] | None = None,
    ) -> MissionStatus:
        """
        Ejecuta misión completa de escaneo.

        Args:
            field_id: Identificador del campo.
            altitude_m: Altitud de vuelo.
            field_polygon: Vértices del campo. Si None, usa demo.

        Returns:
            MissionStatus con resultado final.
        """
        from quantumagrobot.drone_control.flight_planner import FlightPlanner
        from quantumagrobot.drone_control.safety_monitor import SafetyMonitor
        from quantumagrobot.vision.camera_manager import CameraManager

        if field_polygon is None:
            field_polygon = [
                (20.500, -103.300), (20.510, -103.300),
                (20.510, -103.290), (20.500, -103.290),
            ]

        planner = FlightPlanner()
        safety = SafetyMonitor()
        cameras = CameraManager()

        # Pre-flight check
        if not safety.pre_flight_check():
            logger.error("Pre-flight check fallido. Misión abortada.")
            return MissionStatus(
                mission_id=f"mission_{field_id}",
                status="aborted",
                waypoints_total=0, waypoints_completed=0,
                captures_taken=0, elapsed_time_min=0, battery_remaining_pct=100,
            )

        # Planificar vuelo
        plan = planner.plan_survey(field_polygon, altitude_m, f"mission_{field_id}")
        cameras.initialize_sensors(simulate=True)

        # Ejecutar waypoints
        captures = 0
        status = MissionStatus(
            mission_id=plan.mission_id,
            status="executing",
            waypoints_total=len(plan.waypoints),
            waypoints_completed=0,
            captures_taken=0,
            elapsed_time_min=0,
            battery_remaining_pct=100,
        )
        self._current_mission = status

        for i, wp in enumerate(plan.waypoints):
            # Check seguridad
            if not safety.is_safe_to_continue(battery_pct=100 - i * 0.5, wind_speed=5.0):
                logger.warning("Seguridad: retorno a base en waypoint {}", i)
                status.status = "aborted"
                break

            # Captura
            if wp.action == "capture":
                cameras.capture_all(wp.lat, wp.lon, wp.altitude_m)
                captures += 1

            status.waypoints_completed = i + 1
            status.captures_taken = captures

        if status.status == "executing":
            status.status = "completed"

        status.elapsed_time_min = plan.estimated_time_min
        status.battery_remaining_pct = max(0, 100 - len(plan.waypoints) * 0.5)

        logger.info(
            "Misión {}: {} | {}/{} waypoints | {} capturas",
            status.mission_id, status.status,
            status.waypoints_completed, status.waypoints_total, captures,
        )
        return status
