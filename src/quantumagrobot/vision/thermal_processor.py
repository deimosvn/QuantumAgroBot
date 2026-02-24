"""
Procesamiento de imágenes térmicas para detección de anomalías.

Las infecciones fúngicas causan incremento de 1-2°C en temperatura
foliar por cierre estomático, detectable 7-14 días antes de síntomas.

Sensor: FLIR Vue Pro R (640×512, 14-bit, ±2% precisión)

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from loguru import logger


@dataclass
class ThermalAnomaly:
    """Anomalía térmica detectada en el campo."""
    center_row: int
    center_col: int
    area_pixels: int
    mean_temp_c: float
    max_temp_c: float
    delta_from_baseline_c: float
    severity: str           # "low", "medium", "high"
    gps_lat: float | None = None
    gps_lon: float | None = None


@dataclass
class ThermalAnalysisResult:
    """Resultado completo de análisis térmico."""
    baseline_temp_c: float
    mean_temp_c: float
    std_temp_c: float
    anomalies: list[ThermalAnomaly]
    hotspot_mask: NDArray[np.bool_]
    anomaly_pct: float


class ThermalProcessor:
    """
    Procesador de imágenes térmicas para detección de infecciones tempranas.

    Detecta incrementos anómalos de temperatura foliar (hotspots)
    que preceden la aparición de síntomas visibles de enfermedad.

    Example:
        >>> proc = ThermalProcessor(baseline_temp_c=25.0)
        >>> thermal = np.random.randn(512, 640).astype(np.float32) * 2 + 25
        >>> result = proc.analyze(thermal)
        >>> print(f"Anomalías: {len(result.anomalies)}")
    """

    def __init__(
        self,
        baseline_temp_c: float = 25.0,
        infection_delta_c: float = 1.5,
        min_hotspot_area: int = 50,
        smoothing_kernel_size: int = 5,
    ) -> None:
        self._baseline = baseline_temp_c
        self._delta = infection_delta_c
        self._min_area = min_hotspot_area
        self._kernel_size = smoothing_kernel_size
        logger.info(
            "ThermalProcessor | baseline={:.1f}°C delta={:.1f}°C min_area={}px",
            baseline_temp_c, infection_delta_c, min_hotspot_area,
        )

    def preprocess(self, thermal: NDArray[np.float32]) -> NDArray[np.float32]:
        """
        Preprocesamiento: filtrado de ruido + normalización.

        Aplica filtro gaussiano para suavizar ruido del sensor
        manteniendo bordes de hotspots.
        """
        from scipy.ndimage import gaussian_filter
        smoothed = gaussian_filter(thermal, sigma=self._kernel_size / 3.0)
        return smoothed.astype(np.float32)

    def compute_baseline(
        self, thermal: NDArray[np.float32], percentile: float = 50.0
    ) -> float:
        """Calcula temperatura base del campo (mediana robusta)."""
        baseline = float(np.percentile(thermal, percentile))
        logger.debug("Baseline térmico calculado: {:.2f}°C", baseline)
        return baseline

    def detect_hotspots(
        self,
        thermal: NDArray[np.float32],
        baseline: float | None = None,
    ) -> NDArray[np.bool_]:
        """
        Detecta hotspots térmicos (píxeles con ΔT > umbral).

        Args:
            thermal: Imagen térmica en °C.
            baseline: Temperatura base. Si None, se calcula automáticamente.

        Returns:
            Máscara booleana de hotspots.
        """
        if baseline is None:
            baseline = self.compute_baseline(thermal)
        delta_map = thermal - baseline
        hotspot_mask = delta_map > self._delta
        return hotspot_mask

    def _label_connected_components(
        self, mask: NDArray[np.bool_]
    ) -> tuple[NDArray[np.int32], int]:
        """Etiqueta componentes conectados en la máscara."""
        from scipy.ndimage import label
        labeled, num_features = label(mask)
        return labeled.astype(np.int32), int(num_features)

    def extract_anomalies(
        self,
        thermal: NDArray[np.float32],
        hotspot_mask: NDArray[np.bool_],
        baseline: float,
    ) -> list[ThermalAnomaly]:
        """
        Extrae y clasifica anomalías individuales de la máscara.

        Filtra por área mínima y calcula severidad.
        """
        labeled, num_components = self._label_connected_components(hotspot_mask)
        anomalies: list[ThermalAnomaly] = []

        for i in range(1, num_components + 1):
            component_mask = labeled == i
            area = int(np.sum(component_mask))
            if area < self._min_area:
                continue

            temps = thermal[component_mask]
            mean_temp = float(np.mean(temps))
            max_temp = float(np.max(temps))
            delta = mean_temp - baseline

            # Clasificar severidad
            if delta > 3.0:
                severity = "high"
            elif delta > 2.0:
                severity = "medium"
            else:
                severity = "low"

            # Centro de masa
            rows, cols = np.where(component_mask)
            center_row = int(np.mean(rows))
            center_col = int(np.mean(cols))

            anomalies.append(ThermalAnomaly(
                center_row=center_row,
                center_col=center_col,
                area_pixels=area,
                mean_temp_c=mean_temp,
                max_temp_c=max_temp,
                delta_from_baseline_c=delta,
                severity=severity,
            ))

        anomalies.sort(key=lambda a: a.delta_from_baseline_c, reverse=True)
        logger.info(
            "Detectadas {} anomalías térmicas (high={}, medium={}, low={})",
            len(anomalies),
            sum(1 for a in anomalies if a.severity == "high"),
            sum(1 for a in anomalies if a.severity == "medium"),
            sum(1 for a in anomalies if a.severity == "low"),
        )
        return anomalies

    def analyze(
        self,
        thermal: NDArray[np.float32],
        adaptive_baseline: bool = True,
    ) -> ThermalAnalysisResult:
        """
        Análisis completo de imagen térmica.

        Pipeline: preprocess → baseline → hotspots → anomalías

        Args:
            thermal: Imagen térmica cruda en °C.
            adaptive_baseline: Si True, calcula baseline adaptativo.

        Returns:
            ThermalAnalysisResult con anomalías clasificadas.
        """
        processed = self.preprocess(thermal)
        baseline = (
            self.compute_baseline(processed)
            if adaptive_baseline
            else self._baseline
        )
        hotspot_mask = self.detect_hotspots(processed, baseline)
        anomalies = self.extract_anomalies(processed, hotspot_mask, baseline)

        anomaly_pct = float(np.sum(hotspot_mask) / hotspot_mask.size * 100)

        result = ThermalAnalysisResult(
            baseline_temp_c=baseline,
            mean_temp_c=float(np.mean(processed)),
            std_temp_c=float(np.std(processed)),
            anomalies=anomalies,
            hotspot_mask=hotspot_mask,
            anomaly_pct=anomaly_pct,
        )
        logger.info(
            "Análisis térmico completo | baseline={:.1f}°C | anomalías={:.2f}%",
            baseline, anomaly_pct,
        )
        return result

    def temporal_comparison(
        self,
        thermal_t0: NDArray[np.float32],
        thermal_t1: NDArray[np.float32],
    ) -> NDArray[np.float32]:
        """
        Mapa de cambio térmico entre dos capturas temporales.

        Valores positivos indican calentamiento (posible infección progresiva).
        """
        t0 = self.preprocess(thermal_t0)
        t1 = self.preprocess(thermal_t1)
        delta = t1 - t0
        logger.info(
            "Cambio térmico temporal | Δmean={:.2f}°C Δmax={:.2f}°C",
            float(np.mean(delta)), float(np.max(delta)),
        )
        return delta
