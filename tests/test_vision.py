"""
Tests del módulo de visión.
"""

import numpy as np
import pytest

from quantumagrobot.vision.camera_manager import CameraManager, SensorType
from quantumagrobot.vision.ndvi_calculator import NDVICalculator, VegetationIndex
from quantumagrobot.vision.thermal_processor import ThermalProcessor
from quantumagrobot.vision.quality_checker import QualityChecker, QualityStatus


class TestCameraManager:
    """Tests para CameraManager."""

    def test_initialization(self):
        manager = CameraManager()
        assert not manager.is_initialized
        assert manager.capture_count == 0

    def test_initialize_sensors_simulate(self):
        manager = CameraManager()
        status = manager.initialize_sensors(simulate=True)
        assert all(status.values())
        assert manager.is_initialized

    def test_capture_rgb(self):
        manager = CameraManager()
        result = manager.capture_rgb(20.5, -103.3, 30.0)
        assert result.data.ndim == 3
        assert result.data.shape[2] == 3
        assert result.metadata.sensor_type == SensorType.RGB
        assert result.metadata.gps_lat == 20.5
        assert manager.capture_count == 1

    def test_capture_multispectral(self):
        manager = CameraManager()
        result = manager.capture_multispectral(20.5, -103.3, 30.0)
        assert result.data.shape[2] == 5
        assert result.data.dtype == np.float32
        assert result.metadata.sensor_type == SensorType.MULTISPECTRAL

    def test_capture_thermal(self):
        manager = CameraManager()
        result = manager.capture_thermal(20.5, -103.3, 30.0)
        assert result.data.ndim == 2
        assert 15.0 <= result.data.mean() <= 45.0

    def test_capture_all(self):
        manager = CameraManager()
        captures = manager.capture_all(20.5, -103.3, 30.0)
        assert "rgb" in captures
        assert "multispectral" in captures
        assert "thermal" in captures
        assert manager.capture_count == 3

    def test_radiometric_calibration(self):
        manager = CameraManager()
        raw = np.random.rand(100, 100, 5).astype(np.float32) * 0.8
        calibrated = manager.apply_radiometric_calibration(raw, irradiance=1.0)
        assert calibrated.dtype == np.float32
        assert calibrated.min() >= 0.0
        assert calibrated.max() <= 1.0

    def test_shutdown(self):
        manager = CameraManager()
        manager.initialize_sensors(simulate=True)
        assert manager.is_initialized
        manager.shutdown()
        assert not manager.is_initialized


class TestNDVICalculator:
    """Tests para NDVICalculator."""

    def test_ndvi_computation(self, sample_multispectral_image):
        calc = NDVICalculator()
        result = calc.compute_ndvi(sample_multispectral_image)
        assert result.index_type == VegetationIndex.NDVI
        assert result.data.shape == sample_multispectral_image.shape[:2]
        assert -1.0 <= result.min <= result.max <= 1.0
        assert 0 <= result.healthy_pct <= 100

    def test_gndvi_computation(self, sample_multispectral_image):
        calc = NDVICalculator()
        result = calc.compute_gndvi(sample_multispectral_image)
        assert result.index_type == VegetationIndex.GNDVI

    def test_evi_computation(self, sample_multispectral_image):
        calc = NDVICalculator()
        result = calc.compute_evi(sample_multispectral_image)
        assert result.index_type == VegetationIndex.EVI

    def test_ndre_computation(self, sample_multispectral_image):
        calc = NDVICalculator()
        result = calc.compute_ndre(sample_multispectral_image)
        assert result.index_type == VegetationIndex.NDRE

    def test_compute_all(self, sample_multispectral_image):
        calc = NDVICalculator()
        results = calc.compute_all(sample_multispectral_image)
        assert len(results) == 5
        assert VegetationIndex.NDVI in results
        assert VegetationIndex.NDRE in results

    def test_early_stress_detection(self, sample_multispectral_image):
        calc = NDVICalculator()
        # Simular imagen previa con NDRE más alto
        previous = sample_multispectral_image.copy()
        previous[:, :, 4] += 0.1  # Aumentar NIR
        mask = calc.detect_early_stress(sample_multispectral_image, previous)
        assert mask.dtype == np.bool_
        assert mask.shape == sample_multispectral_image.shape[:2]

    def test_safe_division(self):
        calc = NDVICalculator()
        # Imagen con valores cero
        zero_img = np.zeros((100, 100, 5), dtype=np.float32)
        result = calc.compute_ndvi(zero_img)
        assert not np.isnan(result.data).any()
        assert not np.isinf(result.data).any()


class TestThermalProcessor:
    """Tests para ThermalProcessor."""

    def test_analyze(self, sample_thermal_image):
        proc = ThermalProcessor()
        result = proc.analyze(sample_thermal_image)
        assert result.baseline_temp_c > 0
        assert 0 <= result.anomaly_pct <= 100
        assert isinstance(result.anomalies, list)
        assert result.hotspot_mask.shape == sample_thermal_image.shape

    def test_detect_hotspots(self, sample_thermal_image):
        proc = ThermalProcessor(infection_delta_c=1.5)
        mask = proc.detect_hotspots(sample_thermal_image)
        assert mask.dtype == np.bool_
        assert np.any(mask)  # El hotspot artificial debería detectarse

    def test_temporal_comparison(self, sample_thermal_image):
        proc = ThermalProcessor()
        t0 = sample_thermal_image
        t1 = sample_thermal_image + 0.5  # Ligero calentamiento
        delta = proc.temporal_comparison(t0, t1)
        assert delta.shape == sample_thermal_image.shape
        assert float(np.mean(delta)) > 0


class TestQualityChecker:
    """Tests para QualityChecker."""

    def test_good_quality(self, sample_rgb_image):
        checker = QualityChecker()
        report = checker.check(sample_rgb_image)
        assert report.status in (QualityStatus.PASS, QualityStatus.WARNING)
        assert 0 <= report.overall_score <= 1
        assert 0 <= report.cloud_cover_pct <= 100

    def test_sharpness_measurement(self):
        checker = QualityChecker()
        sharp = np.random.rand(200, 200).astype(np.float32)
        blurry = np.ones((200, 200), dtype=np.float32) * 0.5
        score_sharp = checker.measure_sharpness(sharp)
        score_blurry = checker.measure_sharpness(blurry)
        assert score_sharp > score_blurry

    def test_exposure_measurement(self):
        checker = QualityChecker()
        good_exp = np.ones((100, 100, 3), dtype=np.float32) * 0.5
        over_exp = np.ones((100, 100, 3), dtype=np.float32) * 0.95
        assert checker.measure_exposure(good_exp) > checker.measure_exposure(over_exp)
