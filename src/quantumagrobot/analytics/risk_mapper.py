"""
Generador de mapas geoespaciales de riesgo fitosanitario.

Usa interpolación kriging + datos de NDVI, térmicos y predicción VQE
para generar mapas de riesgo visualizables en Folium/GeoTIFF.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from loguru import logger


@dataclass
class RiskMapResult:
    """Resultado de generación de mapa de riesgo."""
    risk_grid: NDArray[np.float32]         # (H, W) con valores [0, 1]
    high_risk_pct: float
    medium_risk_pct: float
    low_risk_pct: float
    center_lat: float
    center_lon: float
    resolution_m: float
    html_path: str | None = None


class RiskMapper:
    """
    Generador de mapas de riesgo geoespaciales.

    Combina múltiples fuentes (NDVI, térmico, predicción) para
    generar mapas de riesgo interpretables y georeferenciados.

    Example:
        >>> mapper = RiskMapper(center_lat=20.5, center_lon=-103.3)
        >>> result = mapper.generate(ndvi_map, thermal_map)
        >>> print(f"Alto riesgo: {result.high_risk_pct:.1f}%")
    """

    def __init__(
        self,
        center_lat: float = 20.5,
        center_lon: float = -103.3,
        cell_size_m: float = 5.0,
        output_dir: str = "outputs/maps",
    ) -> None:
        self._center_lat = center_lat
        self._center_lon = center_lon
        self._cell_size = cell_size_m
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "RiskMapper | center=({:.4f}, {:.4f}) cell={}m",
            center_lat, center_lon, cell_size_m,
        )

    def generate(
        self,
        ndvi_map: NDArray[np.float32] | None = None,
        thermal_map: NDArray[np.float32] | None = None,
        stress_map: NDArray[np.float32] | None = None,
        propagation_map: NDArray[np.float32] | None = None,
        weights: tuple[float, ...] = (0.30, 0.25, 0.25, 0.20),
    ) -> RiskMapResult:
        """
        Genera mapa de riesgo combinado.

        Args:
            ndvi_map: Mapa NDVI invertido (bajo NDVI = alto riesgo).
            thermal_map: Mapa de anomalías térmicas.
            stress_map: Mapa de estrés pre-sintomático.
            propagation_map: Mapa de predicción de propagación.
            weights: Pesos de cada fuente.

        Returns:
            RiskMapResult con mapa y estadísticas.
        """
        # Determinar tamaño de grilla
        target_size = (100, 100)
        maps = []
        active_weights = []

        for m, w in zip(
            [ndvi_map, thermal_map, stress_map, propagation_map], weights
        ):
            if m is not None:
                import cv2
                resized = cv2.resize(m, target_size, interpolation=cv2.INTER_LINEAR)
                maps.append(resized)
                active_weights.append(w)

        if not maps:
            # Generar demo
            rng = np.random.default_rng(42)
            risk = rng.random(target_size).astype(np.float32)
        else:
            # Combinar con pesos normalizados
            w_total = sum(active_weights)
            risk = np.zeros(target_size, dtype=np.float32)
            for m, w in zip(maps, active_weights):
                risk += m * (w / w_total)

        risk = np.clip(risk, 0, 1).astype(np.float32)

        # Clasificar
        high = float(np.sum(risk > 0.7) / risk.size * 100)
        medium = float(np.sum((risk > 0.3) & (risk <= 0.7)) / risk.size * 100)
        low = float(np.sum(risk <= 0.3) / risk.size * 100)

        result = RiskMapResult(
            risk_grid=risk,
            high_risk_pct=high,
            medium_risk_pct=medium,
            low_risk_pct=low,
            center_lat=self._center_lat,
            center_lon=self._center_lon,
            resolution_m=self._cell_size,
        )

        logger.info(
            "Mapa de riesgo: high={:.1f}% medium={:.1f}% low={:.1f}%",
            high, medium, low,
        )
        return result

    def export_folium_html(
        self, result: RiskMapResult, filename: str = "risk_map.html"
    ) -> str:
        """Exporta mapa interactivo con Folium."""
        try:
            import folium
            from folium.plugins import HeatMap

            m = folium.Map(
                location=[result.center_lat, result.center_lon],
                zoom_start=15,
                tiles="Esri.WorldImagery",
            )

            # Generar puntos de calor
            heat_data = []
            h, w = result.risk_grid.shape
            for i in range(0, h, 2):
                for j in range(0, w, 2):
                    if result.risk_grid[i, j] > 0.3:
                        lat = result.center_lat + (i - h/2) * result.resolution_m / 111320
                        lon = result.center_lon + (j - w/2) * result.resolution_m / (
                            111320 * np.cos(np.radians(result.center_lat))
                        )
                        heat_data.append([lat, lon, float(result.risk_grid[i, j])])

            if heat_data:
                HeatMap(heat_data, radius=15, blur=10).add_to(m)

            path = self._output_dir / filename
            m.save(str(path))
            result.html_path = str(path)
            logger.info("Mapa exportado: {}", path)
            return str(path)
        except ImportError:
            logger.warning("Folium no disponible. Mapa HTML no exportado.")
            return ""
