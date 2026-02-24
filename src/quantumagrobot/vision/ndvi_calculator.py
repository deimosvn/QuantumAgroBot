"""
Cálculo de índices de vegetación a partir de imágenes multispectrales.

Índices soportados:
- NDVI  (Normalized Difference Vegetation Index)
- GNDVI (Green NDVI)
- EVI   (Enhanced Vegetation Index)
- NDRE  (Normalized Difference Red-Edge)
- SAVI  (Soil-Adjusted Vegetation Index)

Referencia: Rouse et al. (1974), Huete (1988), Gitelson & Merzlyak (1998)

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from loguru import logger


class VegetationIndex(Enum):
    """Índices de vegetación soportados."""
    NDVI = auto()
    GNDVI = auto()
    EVI = auto()
    NDRE = auto()
    SAVI = auto()


class BandMapping(NamedTuple):
    """Mapeo de bandas espectrales (índices del array multispectral)."""
    blue: int = 0       # ~475 nm
    green: int = 1      # ~560 nm
    red: int = 2        # ~668 nm
    red_edge: int = 3   # ~717 nm
    nir: int = 4        # ~842 nm


@dataclass
class IndexResult:
    """Resultado del cálculo de un índice de vegetación."""
    index_type: VegetationIndex
    data: NDArray[np.float32]
    mean: float
    std: float
    min: float
    max: float
    healthy_pct: float      # % píxeles sanos
    stressed_pct: float     # % píxeles estresados
    critical_pct: float     # % píxeles críticos


class NDVICalculator:
    """
    Calculadora de índices de vegetación multiespectrales.

    Procesa imágenes multispectrales de 5 bandas y genera mapas
    de índices que permiten detectar estrés fisiológico temprano
    antes de que sea visible en RGB.

    Example:
        >>> calc = NDVICalculator()
        >>> ms_image = np.random.rand(960, 1280, 5).astype(np.float32)
        >>> result = calc.compute_ndvi(ms_image)
        >>> print(f"NDVI medio: {result.mean:.3f}")
    """

    def __init__(
        self,
        band_mapping: BandMapping | None = None,
        healthy_threshold: float = 0.6,
        stressed_threshold: float = 0.4,
        critical_threshold: float = 0.2,
        soil_factor: float = 0.5,
    ) -> None:
        self._bands = band_mapping or BandMapping()
        self._healthy_th = healthy_threshold
        self._stressed_th = stressed_threshold
        self._critical_th = critical_threshold
        self._soil_factor = soil_factor
        logger.info(
            "NDVICalculator | healthy>{:.2f} stressed>{:.2f} critical>{:.2f}",
            healthy_threshold, stressed_threshold, critical_threshold,
        )

    @staticmethod
    def _safe_normalized_diff(
        a: NDArray[np.float32], b: NDArray[np.float32], epsilon: float = 1e-8
    ) -> NDArray[np.float32]:
        """Diferencia normalizada con protección contra división por cero."""
        denominator = a + b
        denominator = np.where(np.abs(denominator) < epsilon, epsilon, denominator)
        return ((a - b) / denominator).astype(np.float32)

    def _classify_pixels(self, index_map: NDArray[np.float32]) -> tuple[float, float, float]:
        """Clasifica píxeles en sano/estresado/crítico."""
        total = index_map.size
        if total == 0:
            return 0.0, 0.0, 0.0
        healthy = float(np.sum(index_map >= self._healthy_th) / total * 100)
        stressed = float(
            np.sum((index_map >= self._critical_th) & (index_map < self._healthy_th)) / total * 100
        )
        critical = float(np.sum(index_map < self._critical_th) / total * 100)
        return healthy, stressed, critical

    def _build_result(
        self, index_type: VegetationIndex, data: NDArray[np.float32]
    ) -> IndexResult:
        """Construye resultado con estadísticas."""
        healthy, stressed, critical = self._classify_pixels(data)
        return IndexResult(
            index_type=index_type,
            data=data,
            mean=float(np.nanmean(data)),
            std=float(np.nanstd(data)),
            min=float(np.nanmin(data)),
            max=float(np.nanmax(data)),
            healthy_pct=healthy,
            stressed_pct=stressed,
            critical_pct=critical,
        )

    def compute_ndvi(self, multispectral: NDArray[np.float32]) -> IndexResult:
        """
        NDVI = (NIR - Red) / (NIR + Red)

        Rango: [-1, 1]. Vegetación sana: 0.6-0.9, suelo: 0.1-0.2

        Args:
            multispectral: Imagen (H, W, 5) float32 en reflectancia.

        Returns:
            IndexResult con mapa NDVI.
        """
        nir = multispectral[:, :, self._bands.nir]
        red = multispectral[:, :, self._bands.red]
        ndvi = self._safe_normalized_diff(nir, red)
        ndvi = np.clip(ndvi, -1.0, 1.0)
        result = self._build_result(VegetationIndex.NDVI, ndvi)
        logger.info("NDVI calculado | μ={:.3f} σ={:.3f} | sano={:.1f}%", result.mean, result.std, result.healthy_pct)
        return result

    def compute_gndvi(self, multispectral: NDArray[np.float32]) -> IndexResult:
        """
        GNDVI = (NIR - Green) / (NIR + Green)

        Más sensible a concentración de clorofila que NDVI.
        """
        nir = multispectral[:, :, self._bands.nir]
        green = multispectral[:, :, self._bands.green]
        gndvi = self._safe_normalized_diff(nir, green)
        gndvi = np.clip(gndvi, -1.0, 1.0)
        result = self._build_result(VegetationIndex.GNDVI, gndvi)
        logger.info("GNDVI calculado | μ={:.3f}", result.mean)
        return result

    def compute_evi(self, multispectral: NDArray[np.float32]) -> IndexResult:
        """
        EVI = 2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1)

        Corrige efectos atmosféricos y de suelo. Mejor en zonas densas.
        """
        nir = multispectral[:, :, self._bands.nir]
        red = multispectral[:, :, self._bands.red]
        blue = multispectral[:, :, self._bands.blue]
        denominator = nir + 6.0 * red - 7.5 * blue + 1.0
        denominator = np.where(np.abs(denominator) < 1e-8, 1e-8, denominator)
        evi = (2.5 * (nir - red) / denominator).astype(np.float32)
        evi = np.clip(evi, -1.0, 1.0)
        result = self._build_result(VegetationIndex.EVI, evi)
        logger.info("EVI calculado | μ={:.3f}", result.mean)
        return result

    def compute_ndre(self, multispectral: NDArray[np.float32]) -> IndexResult:
        """
        NDRE = (NIR - RedEdge) / (NIR + RedEdge)

        Excelente para detección de estrés temprano. Cambios en NDRE
        preceden cambios en NDVI por 7-14 días.
        """
        nir = multispectral[:, :, self._bands.nir]
        red_edge = multispectral[:, :, self._bands.red_edge]
        ndre = self._safe_normalized_diff(nir, red_edge)
        ndre = np.clip(ndre, -1.0, 1.0)
        result = self._build_result(VegetationIndex.NDRE, ndre)
        logger.info("NDRE calculado | μ={:.3f} (clave para estrés temprano)", result.mean)
        return result

    def compute_savi(self, multispectral: NDArray[np.float32]) -> IndexResult:
        """
        SAVI = ((NIR - Red) / (NIR + Red + L)) * (1 + L)

        L = factor de corrección de suelo (default 0.5).
        """
        nir = multispectral[:, :, self._bands.nir]
        red = multispectral[:, :, self._bands.red]
        L = self._soil_factor
        denominator = nir + red + L
        denominator = np.where(np.abs(denominator) < 1e-8, 1e-8, denominator)
        savi = (((nir - red) / denominator) * (1.0 + L)).astype(np.float32)
        savi = np.clip(savi, -1.0, 1.0)
        return self._build_result(VegetationIndex.SAVI, savi)

    def compute_all(
        self, multispectral: NDArray[np.float32]
    ) -> dict[VegetationIndex, IndexResult]:
        """Calcula todos los índices de vegetación disponibles."""
        logger.info("Calculando todos los índices de vegetación...")
        return {
            VegetationIndex.NDVI: self.compute_ndvi(multispectral),
            VegetationIndex.GNDVI: self.compute_gndvi(multispectral),
            VegetationIndex.EVI: self.compute_evi(multispectral),
            VegetationIndex.NDRE: self.compute_ndre(multispectral),
            VegetationIndex.SAVI: self.compute_savi(multispectral),
        }

    def detect_early_stress(
        self,
        current: NDArray[np.float32],
        previous: NDArray[np.float32],
        delta_days: int = 7,
    ) -> NDArray[np.bool_]:
        """
        Detecta zonas con caída significativa de NDRE entre capturas.

        Una caída >0.05 en NDRE en 7 días indica estrés temprano
        con alta probabilidad (pre-sintomático).

        Args:
            current: Imagen multispectral actual.
            previous: Imagen multispectral anterior.
            delta_days: Días entre capturas.

        Returns:
            Máscara booleana de zonas con estrés temprano detectado.
        """
        ndre_current = self.compute_ndre(current).data
        ndre_previous = self.compute_ndre(previous).data

        # Ajustar umbral según intervalo temporal
        threshold = 0.05 * (delta_days / 7.0)
        stress_mask = (ndre_previous - ndre_current) > threshold

        affected_pct = float(np.sum(stress_mask) / stress_mask.size * 100)
        logger.warning(
            "Estrés temprano detectado en {:.2f}% del campo (Δ NDRE > {:.3f})",
            affected_pct, threshold,
        )
        return stress_mask
