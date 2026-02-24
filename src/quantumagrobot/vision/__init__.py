"""
Módulo de visión artificial multispectral.

Procesamiento de imágenes RGB, multiespectrales (5 bandas), térmicas y LiDAR
para la detección temprana de estrés en cultivos.
"""

from quantumagrobot.vision.camera_manager import CameraManager
from quantumagrobot.vision.ndvi_calculator import NDVICalculator
from quantumagrobot.vision.thermal_processor import ThermalProcessor
from quantumagrobot.vision.quality_checker import QualityChecker

__all__ = ["CameraManager", "NDVICalculator", "ThermalProcessor", "QualityChecker"]
