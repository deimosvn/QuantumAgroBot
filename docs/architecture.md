# Arquitectura Técnica — QuantumAgroBot

## Visión General

QuantumAgroBot es un sistema integrado que combina visión multispectral, inteligencia artificial
y computación cuántica para la detección predictiva de enfermedades en cultivos agrícolas.

## Diagrama de Componentes

```
                    ┌────────────────────┐
                    │  DJI Matrice 300   │
                    │  RTK + Sensores    │
                    └────────┬───────────┘
                             │
                ┌────────────▼────────────┐
                │     NVIDIA Jetson Orin  │
                │   (Edge Processing)     │
                └────────────┬────────────┘
                             │
            ┌────────────────┼────────────────┐
            │                │                │
   ┌────────▼──────┐  ┌─────▼──────┐  ┌──────▼──────┐
   │  Vision Module │  │ AI Module  │  │   Quantum   │
   │  • Camera Mgr  │  │ • YOLO     │  │  • QAOA     │
   │  • NDVI Calc   │  │ • ResNet   │  │  • VQE      │
   │  • Thermal     │  │ • StressCNN│  │  • QMPC     │
   │  • Quality     │  │ • U-Net    │  │  • QML      │
   └────────┬──────┘  └─────┬──────┘  └──────┬──────┘
            │                │                │
            └────────────────┼────────────────┘
                             │
                ┌────────────▼────────────┐
                │    Analytics Engine     │
                │  • Prediction           │
                │  • Risk Mapping         │
                │  • Treatment Recs       │
                │  • Cost Analysis        │
                └────────────┬────────────┘
                             │
                ┌────────────▼────────────┐
                │    Dashboard (Dash)     │
                │  • KPIs en tiempo real  │
                │  • Mapas interactivos   │
                │  • Alertas              │
                └─────────────────────────┘
```

## Flujo de Datos

1. **Captura** — Los sensores del dron capturan imágenes RGB, multispectral (5 bandas)
   y térmica simultáneamente
2. **Preprocesamiento** — Calibración radiométrica, control de calidad, alineación de bandas
3. **Índices** — Cálculo de NDVI, GNDVI, EVI, NDRE, SAVI a partir de las 5 bandas
4. **Detección** — Pipeline de IA ensemble con 4 modelos de votación ponderada
5. **Análisis Cuántico** — QAOA para rutas, VQE para propagación, QMPC para dosificación
6. **Reporte** — Generación de informes, mapas de riesgo, recomendaciones de tratamiento
7. **Almacenamiento** — Persistencia en PostgreSQL/SQLite, sincronización en nube

## Módulos

### Vision (`quantumagrobot.vision`)
Gestión de sensores y procesamiento de imágenes multiespectrales.
- `CameraManager` — Interfaz unificada para 4 tipos de sensor
- `NDVICalculator` — 5 índices vegetativos normalizados
- `ThermalProcessor` — Detección de anomalías térmicas por componentes conectados
- `QualityChecker` — Evaluación de nitidez, exposición, nubosidad, ruido

### AI (`quantumagrobot.ai`)
Modelos de deep learning para clasificación y detección.
- `YOLODetector` — Detección de objetos con YOLOv8x (11 clases)
- `DiseaseClassifier` — Clasificación con ResNet-50 (42 enfermedades)
- `StressDetector` — CNN de 8 canales con atención espectral
- `SegmentationModel` — U-Net para segmentación semántica (5 clases)
- `EnsembleClassifier` — Fusión con pesos 0.20/0.35/0.30/0.15

### Quantum (`quantumagrobot.quantum`)
Algoritmos cuánticos ejecutados en simulador Qiskit Aer.
- `QAOARouter` — Optimización de rutas TSP con QAOA + 2-opt
- `VQEPropagation` — Modelo SIR con Hamiltoniano cuántico
- `QMPCController` — Control predictivo cuántico de pesticidas
- `QuantumMLClassifier` — SVM con kernel cuántico ZZFeatureMap

### Analytics (`quantumagrobot.analytics`)
Motor de análisis y generación de reportes.

### Drone Control (`quantumagrobot.drone_control`)
Control autónomo de vuelo con safety checks.

### IoT Integration (`quantumagrobot.iot_integration`)
Conectividad con APIs meteorológicas y nube.

### UI (`quantumagrobot.ui`)
Dashboard web en tiempo real con Dash/Plotly.
