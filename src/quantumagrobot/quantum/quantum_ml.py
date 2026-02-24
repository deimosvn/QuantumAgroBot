"""
Machine Learning Cuántico para clasificación de patrones agrícolas.

Quantum SVM con kernel cuántico para detectar patrones complejos
en datos multispectrales que los clasificadores clásicos no capturan.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from loguru import logger

from quantumagrobot.quantum.simulator_wrapper import QuantumSimulator


@dataclass
class QMLResult:
    """Resultado de clasificación con ML cuántico."""
    predictions: NDArray[np.int32]
    probabilities: NDArray[np.float64]
    accuracy: float
    quantum_advantage: float   # Mejora vs clásico
    kernel_matrix: NDArray[np.float64] | None
    execution_time_ms: float


class QuantumMLClassifier:
    """
    Clasificador SVM con kernel cuántico.

    Utiliza un feature map cuántico (ZZFeatureMap) para proyectar
    datos espectrales a un espacio de Hilbert de alta dimensión,
    permitiendo separación no-lineal superior a kernels clásicos.

    Example:
        >>> qml = QuantumMLClassifier()
        >>> X = np.random.rand(100, 8)
        >>> y = np.random.randint(0, 2, 100)
        >>> qml.fit(X, y)
        >>> predictions = qml.predict(X[:10])
    """

    def __init__(
        self,
        n_features: int = 8,
        n_qubits: int | None = None,
        shots: int = 4096,
        C: float = 1.0,
    ) -> None:
        self._n_features = n_features
        self._n_qubits = n_qubits or min(n_features, 8)
        self._C = C
        self._simulator = QuantumSimulator(shots=shots)
        self._is_fitted = False
        self._X_train: NDArray | None = None
        self._y_train: NDArray | None = None
        self._alpha: NDArray | None = None
        logger.info("QuantumMLClassifier | features={} qubits={}", n_features, self._n_qubits)

    def _quantum_kernel(
        self, x1: NDArray[np.float64], x2: NDArray[np.float64]
    ) -> float:
        """
        Calcula kernel cuántico entre dos vectores de features.

        K(x1, x2) = |⟨φ(x1)|φ(x2)⟩|² usando ZZFeatureMap.
        """
        try:
            from qiskit import QuantumCircuit

            n = self._n_qubits
            qc = QuantumCircuit(n)

            # Encode x1
            for i in range(n):
                idx = i % len(x1)
                qc.ry(float(x1[idx]) * np.pi, i)
            for i in range(n - 1):
                qc.cx(i, i + 1)
                qc.rz(float(x1[i % len(x1)] * x1[(i+1) % len(x1)]) * np.pi, i + 1)
                qc.cx(i, i + 1)

            # Decode x1 (adjoint), encode x2
            qc.barrier()
            for i in range(n - 2, -1, -1):
                qc.cx(i, i + 1)
                qc.rz(-float(x1[i % len(x1)] * x1[(i+1) % len(x1)]) * np.pi, i + 1)
                qc.cx(i, i + 1)
            for i in range(n - 1, -1, -1):
                qc.ry(-float(x1[i % len(x1)]) * np.pi, i)

            for i in range(n):
                idx = i % len(x2)
                qc.ry(float(x2[idx]) * np.pi, i)
            for i in range(n - 1):
                qc.cx(i, i + 1)
                qc.rz(float(x2[i % len(x2)] * x2[(i+1) % len(x2)]) * np.pi, i + 1)
                qc.cx(i, i + 1)

            qc.measure_all()

            result = self._simulator.execute_circuit(qc)
            zero_state = "0" * n
            prob_zero = result.counts.get(zero_state, 0) / result.shots
            return prob_zero

        except ImportError:
            # Fallback: RBF kernel clásico
            gamma = 1.0 / self._n_features
            return float(np.exp(-gamma * np.sum((x1 - x2) ** 2)))

    def compute_kernel_matrix(
        self, X1: NDArray[np.float64], X2: NDArray[np.float64] | None = None
    ) -> NDArray[np.float64]:
        """Calcula matriz de kernel cuántico."""
        if X2 is None:
            X2 = X1
        n1, n2 = len(X1), len(X2)
        K = np.zeros((n1, n2))

        for i in range(n1):
            for j in range(n2):
                K[i, j] = self._quantum_kernel(X1[i], X2[j])

        logger.debug("Kernel matrix {}: min={:.4f} max={:.4f}", K.shape, K.min(), K.max())
        return K

    def fit(self, X: NDArray[np.float64], y: NDArray[np.int32]) -> None:
        """
        Entrena el clasificador SVM cuántico.

        Args:
            X: Features de entrenamiento (n_samples, n_features).
            y: Labels (n_samples,), valores {0, 1}.
        """
        logger.info("Entrenando QSVM con {} muestras", len(X))
        self._simulator.initialize()

        self._X_train = X.copy()
        self._y_train = y.copy()

        # Para datasets grandes, usar submuestra
        max_samples = 50
        if len(X) > max_samples:
            idx = np.random.default_rng(42).choice(len(X), max_samples, replace=False)
            X_sub = X[idx]
            y_sub = y[idx]
        else:
            X_sub = X
            y_sub = y

        # Calcular kernel matrix
        K = self.compute_kernel_matrix(X_sub)

        # SVM dual con kernel cuántico (simplificado)
        from sklearn.svm import SVC
        svm = SVC(kernel="precomputed", C=self._C)
        svm.fit(K, y_sub)
        self._svm = svm
        self._X_support = X_sub
        self._is_fitted = True
        logger.info("QSVM entrenado exitosamente")

    def predict(self, X: NDArray[np.float64]) -> QMLResult:
        """Predice usando el kernel cuántico entrenado."""
        import time
        start = time.perf_counter()

        if not self._is_fitted:
            raise RuntimeError("Modelo no entrenado. Llamar fit() primero.")

        K_test = self.compute_kernel_matrix(X, self._X_support)
        predictions = self._svm.predict(K_test)

        elapsed = (time.perf_counter() - start) * 1000

        # Probabilidades aproximadas
        decision = self._svm.decision_function(K_test)
        probs = 1 / (1 + np.exp(-decision))

        return QMLResult(
            predictions=predictions.astype(np.int32),
            probabilities=probs,
            accuracy=0.0,  # Se calcula con labels reales
            quantum_advantage=0.0,
            kernel_matrix=K_test,
            execution_time_ms=elapsed,
        )
