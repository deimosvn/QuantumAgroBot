"""
Fixtures compartidas para tests de QuantumAgroBot.
"""

import numpy as np
import pytest


@pytest.fixture
def sample_rgb_image() -> np.ndarray:
    """Imagen RGB de ejemplo (640×640×3)."""
    rng = np.random.default_rng(42)
    return rng.random((640, 640, 3)).astype(np.float32)


@pytest.fixture
def sample_multispectral_image() -> np.ndarray:
    """Imagen multispectral de ejemplo (960×1280×5)."""
    rng = np.random.default_rng(42)
    img = rng.random((960, 1280, 5)).astype(np.float32)
    # Simular reflectancias realistas
    img[:, :, 0] *= 0.1  # Blue - baja reflectancia
    img[:, :, 1] *= 0.15  # Green
    img[:, :, 2] *= 0.1  # Red - absorción clorofila
    img[:, :, 3] *= 0.3  # RedEdge
    img[:, :, 4] *= 0.5  # NIR - alta reflectancia
    return img


@pytest.fixture
def sample_thermal_image() -> np.ndarray:
    """Imagen térmica (512×640) en °C."""
    rng = np.random.default_rng(42)
    base = 25.0
    thermal = rng.standard_normal((512, 640)).astype(np.float32) * 2.0 + base
    # Agregar hotspot artificial
    thermal[200:250, 300:350] += 3.0
    return thermal


@pytest.fixture
def sample_field_polygon() -> list[tuple[float, float]]:
    """Polígono de campo de ejemplo."""
    return [
        (20.500, -103.300),
        (20.510, -103.300),
        (20.510, -103.290),
        (20.500, -103.290),
    ]


@pytest.fixture
def sample_infection_map() -> np.ndarray:
    """Mapa de infección de ejemplo (50×50)."""
    rng = np.random.default_rng(42)
    infection = rng.random((50, 50)).astype(np.float32) * 0.3
    # Foco de infección
    infection[20:30, 20:30] = rng.uniform(0.6, 0.9, (10, 10)).astype(np.float32)
    return infection
