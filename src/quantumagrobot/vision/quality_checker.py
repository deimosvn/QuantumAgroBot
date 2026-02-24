"""
Verificación de calidad de imágenes capturadas.

Evalúa: nitidez, exposición, cobertura de nubes, artefactos de sensor,
y descarta capturas que no cumplan estándares mínimos.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

import numpy as np
from numpy.typing import NDArray
from loguru import logger


class QualityStatus(Enum):
    """Estado de calidad de una imagen."""
    PASS = auto()
    WARNING = auto()
    FAIL = auto()


@dataclass
class QualityReport:
    """Reporte de calidad de una imagen."""
    status: QualityStatus
    sharpness_score: float       # 0-1 (Laplacian variance normalizado)
    exposure_score: float        # 0-1 (1 = exposición óptima)
    cloud_cover_pct: float       # 0-100
    noise_level: float           # 0-1
    overall_score: float         # 0-1 (ponderado)
    issues: list[str]


class QualityChecker:
    """
    Verificador de calidad de imágenes para asegurar datos confiables.

    Evalúa nitidez, exposición, ruido y cobertura de nubes.

    Example:
        >>> checker = QualityChecker()
        >>> image = np.random.rand(960, 1280, 3).astype(np.float32)
        >>> report = checker.check(image)
        >>> report.status
        QualityStatus.PASS
    """

    def __init__(
        self,
        min_sharpness: float = 0.3,
        min_exposure: float = 0.2,
        max_cloud_cover: float = 50.0,
        max_noise: float = 0.5,
        min_overall: float = 0.5,
    ) -> None:
        self._min_sharpness = min_sharpness
        self._min_exposure = min_exposure
        self._max_cloud = max_cloud_cover
        self._max_noise = max_noise
        self._min_overall = min_overall

    def measure_sharpness(self, image: NDArray[np.float32]) -> float:
        """
        Mide nitidez usando varianza del Laplaciano.

        Mayor varianza → imagen más nítida.
        """
        if image.ndim == 3:
            gray = np.mean(image, axis=2)
        else:
            gray = image

        # Kernel Laplaciano 3x3
        laplacian_kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
        from scipy.signal import convolve2d
        laplacian = convolve2d(gray, laplacian_kernel, mode="same", boundary="symm")
        variance = float(np.var(laplacian))
        # Normalizar a [0, 1] con umbral empírico
        score = min(variance / 0.1, 1.0)
        return score

    def measure_exposure(self, image: NDArray[np.float32]) -> float:
        """
        Evalúa la exposición de la imagen.

        Penaliza sobre-exposición y sub-exposición.
        """
        mean_val = float(np.mean(image))
        # Óptimo alrededor de 0.45-0.55 para reflectancia
        optimal = 0.5
        deviation = abs(mean_val - optimal)
        score = max(0.0, 1.0 - deviation * 2.0)
        return score

    def estimate_cloud_cover(self, image: NDArray[np.float32]) -> float:
        """
        Estima cobertura de nubes para imágenes RGB.

        Píxeles muy brillantes y de bajo contraste → nube.
        """
        if image.ndim == 3 and image.shape[2] >= 3:
            brightness = np.mean(image, axis=2)
        else:
            brightness = image
        cloud_threshold = 0.85
        cloud_pixels = np.sum(brightness > cloud_threshold)
        cloud_pct = float(cloud_pixels / brightness.size * 100)
        return cloud_pct

    def measure_noise(self, image: NDArray[np.float32]) -> float:
        """
        Estima nivel de ruido usando MAD (Median Absolute Deviation).
        """
        if image.ndim == 3:
            gray = np.mean(image, axis=2)
        else:
            gray = image
        # Estimación robusta de sigma usando MAD
        from scipy.signal import convolve2d
        high_pass = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float32)
        filtered = convolve2d(gray, high_pass, mode="same", boundary="symm")
        mad = float(np.median(np.abs(filtered - np.median(filtered))))
        sigma_est = mad * 1.4826
        # Normalizar
        noise_level = min(sigma_est / 0.5, 1.0)
        return noise_level

    def check(self, image: NDArray[np.float32]) -> QualityReport:
        """
        Verificación completa de calidad de imagen.

        Args:
            image: Imagen en formato float32 [0, 1].

        Returns:
            QualityReport con puntuaciones y problemas detectados.
        """
        issues: list[str] = []

        sharpness = self.measure_sharpness(image)
        exposure = self.measure_exposure(image)
        cloud_cover = self.estimate_cloud_cover(image)
        noise = self.measure_noise(image)

        if sharpness < self._min_sharpness:
            issues.append(f"Baja nitidez ({sharpness:.2f} < {self._min_sharpness})")
        if exposure < self._min_exposure:
            issues.append(f"Exposición deficiente ({exposure:.2f})")
        if cloud_cover > self._max_cloud:
            issues.append(f"Alta cobertura de nubes ({cloud_cover:.1f}%)")
        if noise > self._max_noise:
            issues.append(f"Alto nivel de ruido ({noise:.2f})")

        # Overall ponderado
        overall = (
            0.35 * sharpness
            + 0.25 * exposure
            + 0.20 * (1.0 - cloud_cover / 100.0)
            + 0.20 * (1.0 - noise)
        )

        if issues and overall < self._min_overall:
            status = QualityStatus.FAIL
        elif issues:
            status = QualityStatus.WARNING
        else:
            status = QualityStatus.PASS

        report = QualityReport(
            status=status,
            sharpness_score=sharpness,
            exposure_score=exposure,
            cloud_cover_pct=cloud_cover,
            noise_level=noise,
            overall_score=overall,
            issues=issues,
        )

        logger.info(
            "Calidad: {} | overall={:.2f} sharp={:.2f} exp={:.2f} cloud={:.1f}% noise={:.2f}",
            status.name, overall, sharpness, exposure, cloud_cover, noise,
        )
        return report
