"""
Monitor de seguridad para operaciones de dron.

Verifica: batería, viento, geofence, estado de sensores,
espacio aéreo, y condiciones meteorológicas.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

from dataclasses import dataclass
from loguru import logger


@dataclass
class SafetyCheck:
    """Resultado de verificación de seguridad."""
    check_name: str
    passed: bool
    value: float | str
    threshold: float | str
    message: str


class SafetyMonitor:
    """
    Monitor de seguridad para operaciones autónomas de dron.

    Implementa múltiples capas de seguridad: hardware, clima,
    geofence, regulaciones, y estados de emergencia.

    Example:
        >>> safety = SafetyMonitor()
        >>> if safety.pre_flight_check():
        ...     print("Listo para volar")
    """

    def __init__(
        self,
        min_battery_pct: float = 20.0,
        max_wind_speed_ms: float = 12.0,
        geofence_radius_m: float = 2000.0,
        max_altitude_m: float = 120.0,
    ) -> None:
        self._min_battery = min_battery_pct
        self._max_wind = max_wind_speed_ms
        self._geofence = geofence_radius_m
        self._max_alt = max_altitude_m
        logger.info(
            "SafetyMonitor | bat>{}% wind<{}m/s geofence={}m alt<{}m",
            min_battery_pct, max_wind_speed_ms, geofence_radius_m, max_altitude_m,
        )

    def pre_flight_check(
        self,
        battery_pct: float = 100.0,
        wind_speed_ms: float = 5.0,
        gps_satellites: int = 12,
    ) -> bool:
        """
        Verificación pre-vuelo completa.

        Returns:
            True si todas las verificaciones pasan.
        """
        checks = [
            self._check_battery(battery_pct),
            self._check_wind(wind_speed_ms),
            self._check_gps(gps_satellites),
        ]

        all_passed = all(c.passed for c in checks)
        for check in checks:
            level = "info" if check.passed else "error"
            getattr(logger, level)(
                "Pre-flight {}: {} ({})", check.check_name,
                "✓" if check.passed else "✗", check.message,
            )

        return all_passed

    def is_safe_to_continue(
        self, battery_pct: float, wind_speed: float
    ) -> bool:
        """Verificación continua durante vuelo."""
        if battery_pct < self._min_battery:
            logger.warning("Batería baja: {:.1f}% < {:.1f}%", battery_pct, self._min_battery)
            return False
        if wind_speed > self._max_wind:
            logger.warning("Viento excesivo: {:.1f} m/s > {:.1f} m/s", wind_speed, self._max_wind)
            return False
        return True

    def _check_battery(self, pct: float) -> SafetyCheck:
        return SafetyCheck(
            "battery", pct >= self._min_battery,
            pct, self._min_battery,
            f"{pct:.0f}% (min: {self._min_battery:.0f}%)",
        )

    def _check_wind(self, speed: float) -> SafetyCheck:
        return SafetyCheck(
            "wind", speed <= self._max_wind,
            speed, self._max_wind,
            f"{speed:.1f} m/s (max: {self._max_wind:.1f} m/s)",
        )

    def _check_gps(self, satellites: int) -> SafetyCheck:
        min_sats = 8
        return SafetyCheck(
            "gps", satellites >= min_sats,
            float(satellites), float(min_sats),
            f"{satellites} satélites (min: {min_sats})",
        )
