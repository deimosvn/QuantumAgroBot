"""
Tests del módulo de analítica.
"""

import numpy as np
import pytest

from quantumagrobot.analytics.prediction_engine import PredictionEngine
from quantumagrobot.analytics.risk_mapper import RiskMapper
from quantumagrobot.analytics.treatment_recommender import TreatmentRecommender
from quantumagrobot.analytics.cost_analyzer import CostAnalyzer


class TestPredictionEngine:
    """Tests para PredictionEngine."""

    def test_initialization(self):
        engine = PredictionEngine(simulate=True)
        assert engine is not None

    def test_generate_report(self, sample_multispectral_image, sample_thermal_image):
        engine = PredictionEngine(simulate=True)
        report = engine.generate_field_report(
            multispectral=sample_multispectral_image,
            thermal=sample_thermal_image,
            field_id="CAMPO-001",
        )
        assert report["field_id"] == "CAMPO-001"
        assert "timestamp" in report
        assert "vegetation_indices" in report
        assert "risk_level" in report
        assert report["risk_level"] in ("bajo", "medio", "alto", "crítico")

    def test_risk_level_categories(self):
        engine = PredictionEngine(simulate=True)
        assert engine.risk_from_score(0.1) == "bajo"
        assert engine.risk_from_score(0.4) == "medio"
        assert engine.risk_from_score(0.7) == "alto"
        assert engine.risk_from_score(0.95) == "crítico"


class TestRiskMapper:
    """Tests para RiskMapper."""

    def test_initialization(self):
        mapper = RiskMapper()
        assert mapper is not None

    def test_compute_risk(self, sample_multispectral_image, sample_thermal_image):
        mapper = RiskMapper()
        risk = mapper.compute_combined_risk(
            ndvi_map=sample_multispectral_image[:, :, 3],  # canal NIR como proxy
            thermal_map=sample_thermal_image,
        )
        assert risk.shape == sample_thermal_image.shape
        assert 0 <= risk.min()
        assert risk.max() <= 1.0

    def test_generate_html_map(self, sample_field_polygon, tmp_path):
        mapper = RiskMapper()
        risk_data = np.random.rand(10, 10).astype(np.float32)
        out_path = tmp_path / "risk_map.html"
        mapper.generate_folium_map(
            risk_data=risk_data,
            bounds=sample_field_polygon,
            output_path=str(out_path),
        )
        assert out_path.exists()
        content = out_path.read_text()
        assert "leaflet" in content.lower() or "folium" in content.lower()


class TestTreatmentRecommender:
    """Tests para TreatmentRecommender."""

    def test_initialization(self):
        rec = TreatmentRecommender()
        assert rec is not None

    def test_recommend_for_disease(self):
        rec = TreatmentRecommender()
        recommendation = rec.recommend(
            disease="tizón_tardío",
            severity="alta",
            crop="tomate",
        )
        assert "product" in recommendation
        assert "dosage_l_ha" in recommendation
        assert "interval_days" in recommendation
        assert recommendation["dosage_l_ha"] > 0

    def test_recommend_organic_option(self):
        rec = TreatmentRecommender()
        recommendation = rec.recommend(
            disease="roya",
            severity="media",
            crop="maíz",
            organic_only=True,
        )
        assert recommendation["organic"] is True

    def test_unknown_disease_fallback(self):
        rec = TreatmentRecommender()
        recommendation = rec.recommend(
            disease="enfermedad_ficticia",
            severity="baja",
            crop="trigo",
        )
        assert "product" in recommendation  # Debe dar recomendación genérica


class TestCostAnalyzer:
    """Tests para CostAnalyzer."""

    def test_initialization(self):
        analyzer = CostAnalyzer()
        assert analyzer is not None

    def test_roi_analysis(self):
        analyzer = CostAnalyzer()
        roi = analyzer.calculate_roi(
            hectares=500,
            crop="maíz",
        )
        assert "total_investment" in roi
        assert "annual_savings" in roi
        assert "roi_pct" in roi
        assert roi["total_investment"] > 0
        assert roi["roi_pct"] > 0

    def test_per_hectare_cost(self):
        analyzer = CostAnalyzer()
        cost = analyzer.cost_per_hectare(hectares=100)
        assert cost > 0

    def test_comparison_traditional(self):
        analyzer = CostAnalyzer()
        comparison = analyzer.compare_vs_traditional(
            hectares=200,
            crop="maíz",
        )
        assert "traditional_cost" in comparison
        assert "quantum_cost" in comparison
        assert "savings_pct" in comparison
        assert comparison["savings_pct"] > 0
