"""
Módulo de computación cuántica para optimización agrícola.

- QAOA: Optimización de rutas de tratamiento
- VQE: Predicción de propagación de enfermedades
- QMPC: Control predictivo de pesticidas
- Quantum ML: SVM cuántico para patrones
"""

from quantumagrobot.quantum.qaoa_routing import QAOARouter
from quantumagrobot.quantum.vqe_propagation import VQEPropagation
from quantumagrobot.quantum.qmpc_control import QMPCController
from quantumagrobot.quantum.quantum_ml import QuantumMLClassifier
from quantumagrobot.quantum.simulator_wrapper import QuantumSimulator

__all__ = [
    "QAOARouter",
    "VQEPropagation",
    "QMPCController",
    "QuantumMLClassifier",
    "QuantumSimulator",
]
