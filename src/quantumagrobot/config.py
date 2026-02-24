"""
Configuración centralizada del sistema QuantumAgroBot.

Carga config.yaml y expone parámetros como objeto tipado.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _load_yaml(path: Path | None = None) -> dict[str, Any]:
    """Lee el archivo YAML de configuración."""
    if path is None:
        path = _PROJECT_ROOT / "config.yaml"
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@dataclass(frozen=True)
class VisionConfig:
    rgb_resolution: tuple[int, int] = (4056, 3040)
    multispectral_bands: int = 5
    multispectral_resolution: tuple[int, int] = (1280, 960)
    thermal_resolution: tuple[int, int] = (640, 512)
    capture_interval_ms: int = 500
    ndvi_healthy: float = 0.6
    ndvi_stressed: float = 0.4
    ndvi_critical: float = 0.2
    thermal_baseline_c: float = 25.0
    infection_delta_c: float = 1.5


@dataclass(frozen=True)
class AIConfig:
    yolo_model: str = "models/yolov8x_agrobot.pt"
    yolo_conf: float = 0.45
    yolo_iou: float = 0.5
    yolo_size: int = 640
    disease_model: str = "models/resnet50_diseases.pth"
    num_disease_classes: int = 42
    stress_model: str = "models/stress_cnn_early.pth"
    prediction_horizon_days: int = 14
    segmentation_model: str = "models/unet_segmentation.pth"
    device: str = "cuda:0"


@dataclass(frozen=True)
class QuantumConfig:
    backend: str = "aer_simulator"
    shots: int = 4096
    optimization_level: int = 3
    qaoa_layers: int = 4
    qaoa_max_iter: int = 200
    vqe_reps: int = 3
    vqe_max_iter: int = 500
    qmpc_horizon_days: int = 14


@dataclass(frozen=True)
class DroneConfig:
    model: str = "DJI Matrice 300 RTK"
    max_altitude_m: float = 120.0
    cruise_speed_ms: float = 12.0
    max_flight_time_min: float = 55.0
    min_battery_pct: float = 20.0
    max_wind_speed_ms: float = 12.0
    geofence_radius_m: float = 2000.0
    overlap_pct: float = 75.0
    sidelap_pct: float = 65.0
    default_altitude_m: float = 30.0


@dataclass
class Settings:
    """Configuración global de QuantumAgroBot."""

    environment: str = "development"
    vision: VisionConfig = field(default_factory=VisionConfig)
    ai: AIConfig = field(default_factory=AIConfig)
    quantum: QuantumConfig = field(default_factory=QuantumConfig)
    drone: DroneConfig = field(default_factory=DroneConfig)
    db_url: str = "sqlite:///quantumagrobot.db"
    log_level: str = "INFO"

    @classmethod
    def from_yaml(cls, path: Path | None = None) -> Settings:
        """Construye Settings a partir de config.yaml."""
        raw = _load_yaml(path)
        env = os.getenv("QAGROBOT_ENV", raw.get("environment", "development"))
        return cls(
            environment=env,
            vision=VisionConfig(
                ndvi_healthy=raw.get("vision", {}).get("ndvi", {}).get("healthy_threshold", 0.6),
                ndvi_stressed=raw.get("vision", {}).get("ndvi", {}).get("stressed_threshold", 0.4),
                ndvi_critical=raw.get("vision", {}).get("ndvi", {}).get("critical_threshold", 0.2),
                thermal_baseline_c=raw.get("vision", {})
                .get("thermal", {})
                .get("ambient_baseline_celsius", 25.0),
                infection_delta_c=raw.get("vision", {})
                .get("thermal", {})
                .get("infection_delta_celsius", 1.5),
            ),
            ai=AIConfig(
                device=raw.get("ai", {}).get("yolo", {}).get("device", "cuda:0"),
                num_disease_classes=raw.get("ai", {})
                .get("disease_classifier", {})
                .get("num_classes", 42),
            ),
            quantum=QuantumConfig(
                backend=raw.get("quantum", {}).get("backend", "aer_simulator"),
                shots=raw.get("quantum", {}).get("shots", 4096),
            ),
            db_url=raw.get("database", {}).get(
                "url", "sqlite:///quantumagrobot.db"
            ),
            log_level=raw.get("logging", {}).get("level", "INFO"),
        )


# Singleton accesible como `from quantumagrobot.config import settings`
settings = Settings.from_yaml()
