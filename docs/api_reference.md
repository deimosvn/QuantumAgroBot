# Guía de API — QuantumAgroBot

## Inicio Rápido

```python
from quantumagrobot.vision import CameraManager, NDVICalculator
from quantumagrobot.ai import EnsembleClassifier
from quantumagrobot.quantum import QAOARouter, VQEPropagation
```

## Vision API

### CameraManager

```python
camera = CameraManager()
camera.initialize_sensors(simulate=True)

# Captura individual
rgb_result = camera.capture_rgb(lat=20.5, lon=-103.3, altitude=30.0)
ms_result = camera.capture_multispectral(lat=20.5, lon=-103.3, altitude=30.0)
thermal_result = camera.capture_thermal(lat=20.5, lon=-103.3, altitude=30.0)

# Captura simultánea
all_captures = camera.capture_all(lat=20.5, lon=-103.3, altitude=30.0)

# Calibración radiométrica
calibrated = camera.apply_radiometric_calibration(raw_data, irradiance=1.0)

camera.shutdown()
```

### NDVICalculator

```python
calc = NDVICalculator()

# Índices individuales
ndvi = calc.compute_ndvi(multispectral_5band)
gndvi = calc.compute_gndvi(multispectral_5band)
evi = calc.compute_evi(multispectral_5band)
ndre = calc.compute_ndre(multispectral_5band)

# Todos los índices
all_indices = calc.compute_all(multispectral_5band)

# Detección temprana de estrés
stress_mask = calc.detect_early_stress(current_image, previous_image)
```

### ThermalProcessor

```python
proc = ThermalProcessor(infection_delta_c=2.0)
result = proc.analyze(thermal_image)
# result.baseline_temp_c, result.anomaly_pct, result.anomalies, result.hotspot_mask

hotspot_mask = proc.detect_hotspots(thermal_image)
delta_map = proc.temporal_comparison(thermal_t0, thermal_t1)
```

## AI API

### EnsembleClassifier

```python
ensemble = EnsembleClassifier(simulate=True)
diagnosis = ensemble.diagnose(
    rgb_image=rgb_array,
    multispectral_image=ms_array,
)
# diagnosis['primary_disease'], diagnosis['confidence'],
# diagnosis['severity'], diagnosis['days_to_visible']
```

### DiseaseClassifier

```python
clf = DiseaseClassifier(simulate=True)
result = clf.classify(rgb_image)
# result['disease'], result['confidence'], result['severity']

top_5 = clf.classify_top_k(rgb_image, k=5)
severity = clf.estimate_severity(rgb_image)
```

## Quantum API

### QAOARouter

```python
router = QAOARouter()
zones = [
    {"id": "Z1", "lat": 20.50, "lon": -103.30, "priority": 3},
    {"id": "Z2", "lat": 20.52, "lon": -103.28, "priority": 5},
]
result = router.optimize_route(zones)
# result['route'], result['total_distance_km'], result['improvement_pct']
```

### VQEPropagation

```python
vqe = VQEPropagation()

propagation = vqe.predict_propagation(infection_map, days_ahead=14)
# propagation['risk_map'], propagation['peak_day'], propagation['r0_estimate']

sir = vqe.run_sir_model(s0=0.95, i0=0.05, r0=0.0, beta=0.3, gamma=0.1, days=30)
# sir['S'], sir['I'], sir['R']
```

### QMPCController

```python
ctrl = QMPCController()
plan = ctrl.optimize_dosage(infection_map, crop_type="maíz")
# plan['treatment_plan'], plan['total_product_liters'], plan['reduction_pct']

zones = ctrl.segment_zones(infection_map)
```

## Analytics API

### CostAnalyzer

```python
analyzer = CostAnalyzer()
roi = analyzer.calculate_roi(hectares=500, crop="maíz")
comparison = analyzer.compare_vs_traditional(hectares=500, crop="maíz")
```

## CLI

```bash
quantumagrobot scan --field CAMPO-001 --lat 20.5 --lon -103.3
quantumagrobot analyze --image captures/campo.tif
quantumagrobot optimize --zones zones.json
quantumagrobot dashboard --port 8050
```
