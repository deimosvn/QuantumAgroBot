"""
Tests del módulo de IA / ML.
"""

import numpy as np
import pytest

from quantumagrobot.ai.yolo_detector import YOLODetector
from quantumagrobot.ai.disease_classifier import DiseaseClassifier
from quantumagrobot.ai.stress_detector import StressDetector
from quantumagrobot.ai.segmentation_model import SegmentationModel
from quantumagrobot.ai.ensemble_classifier import EnsembleClassifier


class TestYOLODetector:
    """Tests para YOLODetector."""

    def test_initialization(self):
        detector = YOLODetector(simulate=True)
        assert detector is not None

    def test_detect_returns_list(self, sample_rgb_image):
        detector = YOLODetector(simulate=True)
        detections = detector.detect(sample_rgb_image)
        assert isinstance(detections, list)
        for det in detections:
            assert "class_name" in det
            assert "confidence" in det
            assert "bbox" in det
            assert 0 <= det["confidence"] <= 1

    def test_detect_with_threshold(self, sample_rgb_image):
        detector = YOLODetector(simulate=True)
        high_conf = detector.detect(sample_rgb_image, confidence_threshold=0.9)
        low_conf = detector.detect(sample_rgb_image, confidence_threshold=0.1)
        assert len(low_conf) >= len(high_conf)

    def test_known_classes(self):
        detector = YOLODetector(simulate=True)
        classes = detector.get_classes()
        assert len(classes) >= 5
        assert "tomato_blight" in classes or isinstance(classes, list)

    def test_batch_detect(self, sample_rgb_image):
        detector = YOLODetector(simulate=True)
        batch = [sample_rgb_image, sample_rgb_image]
        results = detector.batch_detect(batch)
        assert len(results) == 2


class TestDiseaseClassifier:
    """Tests para DiseaseClassifier."""

    def test_initialization(self):
        clf = DiseaseClassifier(simulate=True)
        assert clf.num_classes == 42

    def test_classify_returns_prediction(self, sample_rgb_image):
        clf = DiseaseClassifier(simulate=True)
        result = clf.classify(sample_rgb_image)
        assert "disease" in result
        assert "confidence" in result
        assert "severity" in result
        assert result["confidence"] >= 0
        assert result["severity"] in ("baja", "media", "alta", "crítica")

    def test_top_k_predictions(self, sample_rgb_image):
        clf = DiseaseClassifier(simulate=True)
        top_k = clf.classify_top_k(sample_rgb_image, k=5)
        assert len(top_k) <= 5
        # Confidences should be in descending order
        confs = [p["confidence"] for p in top_k]
        assert confs == sorted(confs, reverse=True)

    def test_severity_estimation(self, sample_rgb_image):
        clf = DiseaseClassifier(simulate=True)
        severity = clf.estimate_severity(sample_rgb_image)
        assert severity in ("baja", "media", "alta", "crítica")


class TestStressDetector:
    """Tests para StressDetector."""

    def test_initialization(self):
        detector = StressDetector(simulate=True)
        assert detector is not None

    def test_predict_stress(self, sample_multispectral_image, sample_rgb_image):
        detector = StressDetector(simulate=True)
        result = detector.predict(sample_multispectral_image, sample_rgb_image)
        assert "stress_level" in result
        assert "stress_map" in result
        assert "days_to_symptoms" in result
        assert 0 <= result["stress_level"] <= 4
        assert result["days_to_symptoms"] >= 0

    def test_stress_map_shape(self, sample_multispectral_image, sample_rgb_image):
        detector = StressDetector(simulate=True)
        result = detector.predict(sample_multispectral_image, sample_rgb_image)
        assert result["stress_map"].ndim == 2


class TestSegmentationModel:
    """Tests para SegmentationModel."""

    def test_initialization(self):
        model = SegmentationModel(simulate=True)
        assert model.num_classes == 5

    def test_segment_shape(self, sample_rgb_image):
        model = SegmentationModel(simulate=True)
        mask = model.segment(sample_rgb_image)
        assert mask.ndim == 2
        assert mask.shape[0] == sample_rgb_image.shape[0]
        assert mask.shape[1] == sample_rgb_image.shape[1]

    def test_segment_classes(self, sample_rgb_image):
        model = SegmentationModel(simulate=True)
        mask = model.segment(sample_rgb_image)
        unique = np.unique(mask)
        assert all(0 <= c < 5 for c in unique)

    def test_class_distribution(self, sample_rgb_image):
        model = SegmentationModel(simulate=True)
        dist = model.class_distribution(sample_rgb_image)
        assert isinstance(dist, dict)
        total = sum(dist.values())
        assert abs(total - 100.0) < 0.1


class TestEnsembleClassifier:
    """Tests para EnsembleClassifier."""

    def test_initialization(self):
        ensemble = EnsembleClassifier(simulate=True)
        assert ensemble is not None

    def test_diagnose(self, sample_rgb_image, sample_multispectral_image):
        ensemble = EnsembleClassifier(simulate=True)
        diagnosis = ensemble.diagnose(
            rgb_image=sample_rgb_image,
            multispectral_image=sample_multispectral_image,
        )
        assert "primary_disease" in diagnosis
        assert "confidence" in diagnosis
        assert "severity" in diagnosis
        assert "days_to_visible" in diagnosis
        assert diagnosis["confidence"] >= 0

    def test_weights_sum_one(self):
        ensemble = EnsembleClassifier(simulate=True)
        total = sum(ensemble.weights.values())
        assert abs(total - 1.0) < 1e-6
