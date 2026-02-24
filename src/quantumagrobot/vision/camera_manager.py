"""
Gestión unificada de cámaras y sensores para captura multispectral.

Soporta:
- RGB: Sony IMX477 (12.3 MP)
- Multispectral: MicaSense RedEdge-MX (5 bandas)
- Térmica: FLIR Vue Pro R (640×512, 14-bit)
- LiDAR: Livox Mid-360 (240K puntos/s)

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from loguru import logger


class SensorType(Enum):
    """Tipos de sensor soportados."""
    RGB = auto()
    MULTISPECTRAL = auto()
    THERMAL = auto()
    LIDAR = auto()


@dataclass
class CaptureMetadata:
    """Metadatos de una captura de sensor."""
    sensor_type: SensorType
    timestamp: float
    gps_lat: float
    gps_lon: float
    altitude_m: float
    exposure_ms: float
    gain: float
    temperature_c: float | None = None
    sun_irradiance: float | None = None


@dataclass
class CaptureResult:
    """Resultado de una captura individual."""
    data: NDArray[np.float32]
    metadata: CaptureMetadata
    quality_score: float = 1.0


class SensorDriver(Protocol):
    """Protocolo para drivers de sensores."""

    def initialize(self) -> bool: ...
    def capture(self) -> NDArray[np.float32]: ...
    def get_status(self) -> dict[str, Any]: ...
    def shutdown(self) -> None: ...


class CameraManager:
    """
    Orquestador de cámaras y sensores del dron.

    Gestiona la captura sincronizada de múltiples sensores,
    calibración radiométrica y corrección por irradiancia solar.

    Example:
        >>> manager = CameraManager()
        >>> manager.initialize_sensors()
        >>> capture = manager.capture_all(lat=20.5, lon=-103.3, alt=30.0)
        >>> capture.keys()
        dict_keys(['rgb', 'multispectral', 'thermal'])
    """

    def __init__(
        self,
        rgb_resolution: tuple[int, int] = (4056, 3040),
        ms_resolution: tuple[int, int] = (1280, 960),
        thermal_resolution: tuple[int, int] = (640, 512),
        ms_bands: int = 5,
    ) -> None:
        self._rgb_res = rgb_resolution
        self._ms_res = ms_resolution
        self._thermal_res = thermal_resolution
        self._ms_bands = ms_bands
        self._sensors: dict[SensorType, SensorDriver | None] = {
            SensorType.RGB: None,
            SensorType.MULTISPECTRAL: None,
            SensorType.THERMAL: None,
            SensorType.LIDAR: None,
        }
        self._is_initialized = False
        self._capture_count = 0
        logger.info(
            "CameraManager creado | RGB {}×{} | MS {}×{}×{} | Thermal {}×{}",
            *rgb_resolution, *ms_resolution, ms_bands, *thermal_resolution,
        )

    def initialize_sensors(self, simulate: bool = True) -> dict[SensorType, bool]:
        """
        Inicializa todos los sensores del sistema.

        Args:
            simulate: Si True, genera datos sintéticos (para testing/demo).

        Returns:
            Estado de inicialización por sensor.
        """
        status: dict[SensorType, bool] = {}
        for sensor_type in SensorType:
            try:
                if simulate:
                    status[sensor_type] = True
                    logger.info("Sensor {} inicializado (modo simulación)", sensor_type.name)
                else:
                    driver = self._sensors.get(sensor_type)
                    if driver is not None:
                        status[sensor_type] = driver.initialize()
                    else:
                        status[sensor_type] = False
            except Exception as exc:
                logger.error("Error inicializando {}: {}", sensor_type.name, exc)
                status[sensor_type] = False
        self._is_initialized = all(status.values())
        return status

    def capture_rgb(self, lat: float, lon: float, alt: float) -> CaptureResult:
        """Captura imagen RGB de alta resolución."""
        logger.debug("Capturando RGB en ({:.5f}, {:.5f}) alt={:.1f}m", lat, lon, alt)
        data = np.random.rand(self._rgb_res[1], self._rgb_res[0], 3).astype(np.float32)
        metadata = CaptureMetadata(
            sensor_type=SensorType.RGB,
            timestamp=time.time(),
            gps_lat=lat,
            gps_lon=lon,
            altitude_m=alt,
            exposure_ms=2.0,
            gain=1.0,
        )
        self._capture_count += 1
        return CaptureResult(data=data, metadata=metadata)

    def capture_multispectral(self, lat: float, lon: float, alt: float) -> CaptureResult:
        """
        Captura imagen multispectral de 5 bandas.

        Bandas: Blue (475nm), Green (560nm), Red (668nm), RedEdge (717nm), NIR (842nm)
        """
        logger.debug("Capturando multispectral en ({:.5f}, {:.5f})", lat, lon)
        data = np.random.rand(
            self._ms_res[1], self._ms_res[0], self._ms_bands
        ).astype(np.float32)
        # Simular valores de reflectancia realistas [0, 1]
        data = np.clip(data * 0.6 + 0.1, 0.0, 1.0)
        metadata = CaptureMetadata(
            sensor_type=SensorType.MULTISPECTRAL,
            timestamp=time.time(),
            gps_lat=lat,
            gps_lon=lon,
            altitude_m=alt,
            exposure_ms=5.0,
            gain=1.5,
            sun_irradiance=850.0,
        )
        self._capture_count += 1
        return CaptureResult(data=data, metadata=metadata)

    def capture_thermal(self, lat: float, lon: float, alt: float) -> CaptureResult:
        """
        Captura imagen térmica (radiométrica, 14-bit).

        Returns:
            Imagen en grados Celsius (float32).
        """
        logger.debug("Capturando térmico en ({:.5f}, {:.5f})", lat, lon)
        # Simular campo entre 18-35°C
        base_temp = 25.0
        data = (
            np.random.randn(self._thermal_res[1], self._thermal_res[0]).astype(np.float32) * 3.0
            + base_temp
        )
        data = np.clip(data, 15.0, 45.0)
        metadata = CaptureMetadata(
            sensor_type=SensorType.THERMAL,
            timestamp=time.time(),
            gps_lat=lat,
            gps_lon=lon,
            altitude_m=alt,
            exposure_ms=8.33,
            gain=1.0,
            temperature_c=base_temp,
        )
        self._capture_count += 1
        return CaptureResult(data=data, metadata=metadata)

    def capture_all(
        self, lat: float, lon: float, alt: float
    ) -> dict[str, CaptureResult]:
        """
        Captura sincronizada de todos los sensores.

        Args:
            lat: Latitud GPS.
            lon: Longitud GPS.
            alt: Altitud en metros.

        Returns:
            Diccionario con capturas por sensor.
        """
        logger.info("Captura sincronizada @ ({:.5f}, {:.5f}, {:.1f}m)", lat, lon, alt)
        return {
            "rgb": self.capture_rgb(lat, lon, alt),
            "multispectral": self.capture_multispectral(lat, lon, alt),
            "thermal": self.capture_thermal(lat, lon, alt),
        }

    def apply_radiometric_calibration(
        self,
        raw: NDArray[np.float32],
        dark_current: NDArray[np.float32] | None = None,
        flat_field: NDArray[np.float32] | None = None,
        irradiance: float = 1.0,
    ) -> NDArray[np.float32]:
        """
        Calibración radiométrica de imagen multispectral.

        Corrige: dark current, flat field, irradiancia solar.

        Args:
            raw: Imagen cruda del sensor.
            dark_current: Imagen de corriente oscura.
            flat_field: Imagen de campo plano normalizado.
            irradiance: Factor de irradiancia solar.

        Returns:
            Imagen calibrada en reflectancia [0, 1].
        """
        calibrated = raw.copy()
        if dark_current is not None:
            calibrated = calibrated - dark_current
        if flat_field is not None:
            flat_field = np.where(flat_field == 0, 1e-6, flat_field)
            calibrated = calibrated / flat_field
        if irradiance > 0:
            calibrated = calibrated / irradiance
        return np.clip(calibrated, 0.0, 1.0).astype(np.float32)

    @property
    def is_initialized(self) -> bool:
        return self._is_initialized

    @property
    def capture_count(self) -> int:
        return self._capture_count

    def shutdown(self) -> None:
        """Apaga todos los sensores de manera segura."""
        logger.info("Apagando sensores...")
        for stype, driver in self._sensors.items():
            if driver is not None:
                try:
                    driver.shutdown()
                except Exception as exc:
                    logger.warning("Error apagando {}: {}", stype.name, exc)
        self._is_initialized = False
        logger.info("Sensores apagados correctamente")
