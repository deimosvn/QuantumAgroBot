"""
Validadores de datos para el sistema QuantumAgroBot.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class ValidationError(Exception):
    """Error de validación de datos."""


def validate_image(
    image: NDArray[np.float32],
    min_channels: int = 1,
    max_channels: int = 10,
    min_size: int = 32,
) -> bool:
    """
    Valida una imagen para procesamiento.

    Args:
        image: Array NumPy de la imagen.
        min_channels: Mínimo de canales.
        max_channels: Máximo de canales.
        min_size: Tamaño mínimo (pixels).

    Returns:
        True si la imagen es válida.

    Raises:
        ValidationError: Si la imagen no cumple requisitos.
    """
    if not isinstance(image, np.ndarray):
        raise ValidationError(f"Imagen debe ser numpy array, recibido: {type(image)}")

    if image.ndim not in (2, 3):
        raise ValidationError(f"Imagen debe ser 2D o 3D, recibido: {image.ndim}D")

    h = image.shape[0]
    w = image.shape[1]
    if h < min_size or w < min_size:
        raise ValidationError(f"Imagen muy pequeña: {h}×{w} (min: {min_size}×{min_size})")

    if image.ndim == 3:
        channels = image.shape[2]
        if channels < min_channels or channels > max_channels:
            raise ValidationError(
                f"Canales fuera de rango: {channels} (rango: {min_channels}-{max_channels})"
            )

    if np.isnan(image).any():
        raise ValidationError("Imagen contiene NaN")

    if np.isinf(image).any():
        raise ValidationError("Imagen contiene Inf")

    return True


def validate_coordinates(lat: float, lon: float) -> bool:
    """
    Valida coordenadas GPS.

    Args:
        lat: Latitud (-90 a 90).
        lon: Longitud (-180 a 180).

    Returns:
        True si las coordenadas son válidas.

    Raises:
        ValidationError: Si las coordenadas están fuera de rango.
    """
    if not (-90 <= lat <= 90):
        raise ValidationError(f"Latitud fuera de rango: {lat} (debe ser -90 a 90)")
    if not (-180 <= lon <= 180):
        raise ValidationError(f"Longitud fuera de rango: {lon} (debe ser -180 a 180)")
    return True


def validate_battery(pct: float, minimum: float = 10.0) -> bool:
    """Valida nivel de batería."""
    if not (0 <= pct <= 100):
        raise ValidationError(f"Batería inválida: {pct}%")
    if pct < minimum:
        raise ValidationError(f"Batería insuficiente: {pct}% < {minimum}%")
    return True


def validate_altitude(altitude_m: float, max_alt: float = 120.0) -> bool:
    """Valida altitud de vuelo."""
    if altitude_m < 0:
        raise ValidationError(f"Altitud negativa: {altitude_m}m")
    if altitude_m > max_alt:
        raise ValidationError(f"Altitud excesiva: {altitude_m}m > {max_alt}m")
    return True
