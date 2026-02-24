#!/usr/bin/env python3
"""
Script de validación de modelos.

Ejecuta métricas de rendimiento sobre los modelos de IA y cuánticos
usando datos de prueba simulados.

Autor: Diego Eduardo Martinez Cruz
Proyecto: InnovatecNMT 2026
"""

import time
import numpy as np


def benchmark_ndvi(n_images: int = 100):
    """Benchmark de cálculo de NDVI."""
    from quantumagrobot.vision.ndvi_calculator import NDVICalculator

    calc = NDVICalculator()
    rng = np.random.default_rng(42)
    images = [rng.random((960, 1280, 5)).astype(np.float32) for _ in range(n_images)]

    start = time.perf_counter()
    for img in images:
        calc.compute_ndvi(img)
    elapsed = time.perf_counter() - start

    fps = n_images / elapsed
    print(f"  NDVI: {n_images} imágenes en {elapsed:.2f}s ({fps:.1f} FPS)")
    return fps


def benchmark_ensemble():
    """Benchmark del ensemble de IA."""
    from quantumagrobot.ai.ensemble_classifier import EnsembleClassifier

    ensemble = EnsembleClassifier(simulate=True)
    rng = np.random.default_rng(42)
    rgb = rng.random((640, 640, 3)).astype(np.float32)
    ms = rng.random((960, 1280, 5)).astype(np.float32)

    n_runs = 20
    start = time.perf_counter()
    for _ in range(n_runs):
        ensemble.diagnose(rgb_image=rgb, multispectral_image=ms)
    elapsed = time.perf_counter() - start

    latency_ms = (elapsed / n_runs) * 1000
    print(f"  Ensemble: {latency_ms:.1f}ms por diagnóstico ({n_runs} runs)")
    return latency_ms


def benchmark_qaoa():
    """Benchmark de QAOA routing."""
    from quantumagrobot.quantum.qaoa_routing import QAOARouter

    router = QAOARouter()
    zones = [
        {"id": f"Z{i}", "lat": 20.5 + i * 0.01, "lon": -103.3 + i * 0.01, "priority": i}
        for i in range(5)
    ]

    start = time.perf_counter()
    result = router.optimize_route(zones)
    elapsed = time.perf_counter() - start

    print(f"  QAOA (5 zonas): {elapsed:.2f}s, mejora {result['improvement_pct']:.1f}%")
    return elapsed


def benchmark_vqe():
    """Benchmark de VQE propagation."""
    from quantumagrobot.quantum.vqe_propagation import VQEPropagation

    vqe = VQEPropagation()
    rng = np.random.default_rng(42)
    infection_map = rng.random((50, 50)).astype(np.float32)

    start = time.perf_counter()
    result = vqe.predict_propagation(infection_map, days_ahead=14)
    elapsed = time.perf_counter() - start

    print(f"  VQE (14 días): {elapsed:.2f}s, R₀={result['r0_estimate']:.2f}")
    return elapsed


def main():
    print("=" * 60)
    print("  🌾 QuantumAgroBot — Validación de Modelos")
    print("=" * 60)

    print("\n📊 Benchmark de Visión:")
    benchmark_ndvi(50)

    print("\n📊 Benchmark de IA Ensemble:")
    benchmark_ensemble()

    print("\n📊 Benchmark de Computación Cuántica:")
    benchmark_qaoa()
    benchmark_vqe()

    print("\n" + "=" * 60)
    print("  ✅ Validación completada")
    print("=" * 60)


if __name__ == "__main__":
    main()
