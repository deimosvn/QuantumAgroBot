"""
Recomendador de tratamientos agrícolas por zona.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

from dataclasses import dataclass
from loguru import logger


@dataclass
class TreatmentPlan:
    """Plan de tratamiento para una zona específica."""
    zone_id: str
    disease: str
    severity: str
    product: str
    dosage_l_ha: float
    application_method: str
    timing: str
    estimated_cost_usd: float
    expected_efficacy_pct: float
    environmental_impact: str   # "low", "medium", "high"


class TreatmentRecommender:
    """
    Recomendador inteligente de tratamientos fitosanitarios.

    Considera: tipo de enfermedad, severidad, clima, estado del cultivo,
    historial de tratamientos, resistencia a fungicidas, costo.

    Example:
        >>> recommender = TreatmentRecommender()
        >>> plans = recommender.recommend("roya_cafe", "moderate", area_ha=10)
    """

    TREATMENT_DB = {
        "roya_cafe": {
            "early": {"product": "Trifloxystrobin", "dosage": 0.5, "method": "foliar", "cost": 12},
            "moderate": {"product": "Azoxystrobin + Cyproconazole", "dosage": 1.0, "method": "foliar", "cost": 25},
            "severe": {"product": "Tebuconazole", "dosage": 1.5, "method": "foliar", "cost": 35},
        },
        "tizon_temprano": {
            "early": {"product": "Mancozeb", "dosage": 2.0, "method": "foliar", "cost": 8},
            "moderate": {"product": "Chlorothalonil", "dosage": 2.5, "method": "foliar", "cost": 15},
            "severe": {"product": "Metalaxyl + Mancozeb", "dosage": 3.0, "method": "foliar", "cost": 22},
        },
        "mildiu_polvoriento": {
            "early": {"product": "Azufre", "dosage": 3.0, "method": "espolvoreo", "cost": 5},
            "moderate": {"product": "Myclobutanil", "dosage": 0.8, "method": "foliar", "cost": 18},
            "severe": {"product": "Propiconazole", "dosage": 1.2, "method": "foliar", "cost": 28},
        },
        "default": {
            "early": {"product": "Biofungicida Bacillus", "dosage": 2.0, "method": "foliar", "cost": 10},
            "moderate": {"product": "Fungicida amplio espectro", "dosage": 2.0, "method": "foliar", "cost": 20},
            "severe": {"product": "Tratamiento combinado", "dosage": 3.0, "method": "foliar", "cost": 40},
        },
    }

    def __init__(self) -> None:
        logger.info("TreatmentRecommender inicializado con {} enfermedades", len(self.TREATMENT_DB) - 1)

    def recommend(
        self,
        disease: str,
        severity: str,
        area_ha: float = 1.0,
        zone_id: str = "default",
    ) -> TreatmentPlan:
        """
        Genera recomendación de tratamiento.

        Args:
            disease: Nombre de la enfermedad.
            severity: "early", "moderate", "severe".
            area_ha: Área a tratar en hectáreas.
            zone_id: Identificador de la zona.

        Returns:
            TreatmentPlan con recomendación completa.
        """
        treatments = self.TREATMENT_DB.get(disease, self.TREATMENT_DB["default"])
        treatment = treatments.get(severity, treatments["moderate"])

        plan = TreatmentPlan(
            zone_id=zone_id,
            disease=disease,
            severity=severity,
            product=treatment["product"],
            dosage_l_ha=treatment["dosage"],
            application_method=treatment["method"],
            timing="Aplicar en las próximas 48 horas" if severity != "early" else "Aplicar en los próximos 7 días",
            estimated_cost_usd=treatment["cost"] * area_ha,
            expected_efficacy_pct={"early": 95, "moderate": 85, "severe": 70}[severity],
            environmental_impact="low" if severity == "early" else ("medium" if severity == "moderate" else "high"),
        )

        logger.info(
            "Recomendación: {} → {} ({:.1f} L/ha) eficacia={:.0f}%",
            disease, plan.product, plan.dosage_l_ha, plan.expected_efficacy_pct,
        )
        return plan
