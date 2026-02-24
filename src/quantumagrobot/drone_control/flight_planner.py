"""
Planificador de vuelo automático para misiones de escaneo.

Genera rutas de vuelo optimizadas con cobertura completa
del campo, considerando overlap, sidelap, altitud y batería.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from loguru import logger


@dataclass
class Waypoint:
    """Punto de ruta (waypoint) para el dron."""
    lat: float
    lon: float
    altitude_m: float
    speed_ms: float
    action: str = "capture"  # "capture", "hover", "transit"
    heading_deg: float = 0.0


@dataclass
class FlightPlan:
    """Plan de vuelo completo."""
    mission_id: str
    waypoints: list[Waypoint]
    total_distance_km: float
    estimated_time_min: float
    estimated_battery_pct: float
    coverage_area_ha: float
    num_captures: int
    overlap_pct: float
    sidelap_pct: float


class FlightPlanner:
    """
    Planificador de misiones de vuelo para escaneo agrícola.

    Genera patrones de vuelo lawn-mower (zigzag) optimizados
    para cobertura completa con overlap configurable.

    Example:
        >>> planner = FlightPlanner()
        >>> plan = planner.plan_survey(
        ...     field_polygon=[(20.5, -103.3), (20.51, -103.3),
        ...                    (20.51, -103.29), (20.5, -103.29)],
        ...     altitude_m=30
        ... )
        >>> print(f"Waypoints: {len(plan.waypoints)}, Tiempo: {plan.estimated_time_min:.0f}min")
    """

    def __init__(
        self,
        default_altitude_m: float = 30.0,
        cruise_speed_ms: float = 12.0,
        overlap_pct: float = 75.0,
        sidelap_pct: float = 65.0,
        max_flight_time_min: float = 55.0,
    ) -> None:
        self._altitude = default_altitude_m
        self._speed = cruise_speed_ms
        self._overlap = overlap_pct
        self._sidelap = sidelap_pct
        self._max_time = max_flight_time_min
        logger.info(
            "FlightPlanner | alt={}m speed={}m/s overlap={}% sidelap={}%",
            default_altitude_m, cruise_speed_ms, overlap_pct, sidelap_pct,
        )

    def plan_survey(
        self,
        field_polygon: Sequence[tuple[float, float]],
        altitude_m: float | None = None,
        mission_id: str = "survey_001",
    ) -> FlightPlan:
        """
        Genera plan de vuelo para escaneo completo del campo.

        Args:
            field_polygon: Vértices del campo [(lat, lon), ...].
            altitude_m: Altitud de vuelo. Si None, usa default.
            mission_id: Identificador de la misión.

        Returns:
            FlightPlan con waypoints y estimaciones.
        """
        alt = altitude_m or self._altitude

        # Calcular bounding box
        lats = [p[0] for p in field_polygon]
        lons = [p[1] for p in field_polygon]
        min_lat, max_lat = min(lats), max(lats)
        min_lon, max_lon = min(lons), max(lons)

        # Calcular GSD y espaciado entre líneas
        gsd_m = alt * 0.001  # ~1mm/px a 1m, simplificado
        fov_width_m = alt * 1.5  # FOV horizontal aprox
        line_spacing_m = fov_width_m * (1 - self._sidelap / 100)
        capture_spacing_m = fov_width_m * (1 - self._overlap / 100)

        # Convertir a grados
        lat_per_m = 1 / 111320
        lon_per_m = 1 / (111320 * np.cos(np.radians((min_lat + max_lat) / 2)))

        line_spacing_deg = line_spacing_m * lon_per_m
        capture_spacing_deg = capture_spacing_m * lat_per_m

        # Generar patrón lawn-mower
        waypoints: list[Waypoint] = []
        current_lon = min_lon
        direction = 1  # 1 = norte, -1 = sur

        while current_lon <= max_lon:
            if direction == 1:
                lat_start, lat_end = min_lat, max_lat
            else:
                lat_start, lat_end = max_lat, min_lat

            # Puntos de captura a lo largo de la línea
            lat = lat_start
            while (direction == 1 and lat <= lat_end) or (direction == -1 and lat >= lat_end):
                waypoints.append(Waypoint(
                    lat=lat,
                    lon=current_lon,
                    altitude_m=alt,
                    speed_ms=self._speed,
                    action="capture",
                ))
                lat += direction * capture_spacing_deg

            current_lon += line_spacing_deg
            direction *= -1

        # Calcular distancia total
        total_dist_km = self._calculate_total_distance(waypoints)
        est_time = (total_dist_km * 1000 / self._speed) / 60  # minutos
        est_battery = min(100, est_time / self._max_time * 100)

        # Área de cobertura
        area_ha = self._polygon_area_ha(field_polygon)

        plan = FlightPlan(
            mission_id=mission_id,
            waypoints=waypoints,
            total_distance_km=total_dist_km,
            estimated_time_min=est_time,
            estimated_battery_pct=est_battery,
            coverage_area_ha=area_ha,
            num_captures=len(waypoints),
            overlap_pct=self._overlap,
            sidelap_pct=self._sidelap,
        )

        logger.info(
            "Plan de vuelo: {} waypoints | {:.1f}km | {:.0f}min | {:.1f}ha",
            len(waypoints), total_dist_km, est_time, area_ha,
        )
        return plan

    def _calculate_total_distance(self, waypoints: list[Waypoint]) -> float:
        """Calcula distancia total de la ruta en km."""
        total = 0.0
        for i in range(len(waypoints) - 1):
            w1, w2 = waypoints[i], waypoints[i + 1]
            dlat = np.radians(w2.lat - w1.lat)
            dlon = np.radians(w2.lon - w1.lon)
            a = np.sin(dlat/2)**2 + np.cos(np.radians(w1.lat)) * np.cos(np.radians(w2.lat)) * np.sin(dlon/2)**2
            total += 6371 * 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
        return total

    @staticmethod
    def _polygon_area_ha(polygon: Sequence[tuple[float, float]]) -> float:
        """Calcula área de un polígono en hectáreas (Shoelace formula)."""
        n = len(polygon)
        if n < 3:
            return 0.0
        area = 0.0
        for i in range(n):
            j = (i + 1) % n
            lat_m = polygon[i][0] * 111320
            lon_m_i = polygon[i][1] * 111320 * np.cos(np.radians(polygon[i][0]))
            lon_m_j = polygon[j][1] * 111320 * np.cos(np.radians(polygon[j][0]))
            lat_m_j = polygon[j][0] * 111320
            area += lat_m * lon_m_j - lat_m_j * lon_m_i
        return abs(area) / 2 / 10000  # m² → ha
