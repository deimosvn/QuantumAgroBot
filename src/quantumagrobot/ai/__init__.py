"""
Módulo de Inteligencia Artificial para detección de enfermedades.

Modelos: YOLOv8, ResNet-50, CNN estrés temprano, U-Net, Ensemble
"""

from quantumagrobot.ai.yolo_detector import YOLODetector
from quantumagrobot.ai.disease_classifier import DiseaseClassifier
from quantumagrobot.ai.stress_detector import StressDetector
from quantumagrobot.ai.segmentation_model import SegmentationModel
from quantumagrobot.ai.ensemble_classifier import EnsembleClassifier

__all__ = [
    "YOLODetector",
    "DiseaseClassifier",
    "StressDetector",
    "SegmentationModel",
    "EnsembleClassifier",
]
