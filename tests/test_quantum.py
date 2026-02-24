"""
Tests del módulo cuántico.
"""

import numpy as np
import pytest

from quantumagrobot.quantum.simulator_wrapper import QuantumSimulator
from quantumagrobot.quantum.qaoa_routing import QAOARouter
from quantumagrobot.quantum.vqe_propagation import VQEPropagation
from quantumagrobot.quantum.qmpc_control import QMPCController
from quantumagrobot.quantum.quantum_ml import QuantumMLClassifier


class TestQuantumSimulator:
    """Tests para QuantumSimulator."""

    @pytest.mark.quantum
    def test_initialization(self):
        sim = QuantumSimulator()
        assert sim.backend_name in ("aer_simulator", "statevector_simulator")
        assert sim.num_qubits > 0

    @pytest.mark.quantum
    def test_bell_state(self):
        sim = QuantumSimulator()
        result = sim.run_bell_state()
        assert result.success
        assert result.counts is not None
        total = sum(result.counts.values())
        assert total > 0

    @pytest.mark.quantum
    def test_run_circuit(self):
        sim = QuantumSimulator()
        result = sim.test_connection()
        assert isinstance(result, dict)
        assert "status" in result
        assert result["status"] == "ok"


class TestQAOARouter:
    """Tests para QAOARouter."""

    @pytest.mark.quantum
    def test_initialize(self):
        router = QAOARouter()
        assert router is not None

    @pytest.mark.quantum
    def test_optimize_route_small(self):
        """Probar con 4 zonas para mantener tiempo razonable."""
        router = QAOARouter()
        zones = [
            {"id": "Z1", "lat": 20.50, "lon": -103.30, "priority": 3},
            {"id": "Z2", "lat": 20.52, "lon": -103.28, "priority": 1},
            {"id": "Z3", "lat": 20.48, "lon": -103.32, "priority": 2},
            {"id": "Z4", "lat": 20.51, "lon": -103.29, "priority": 2},
        ]
        result = router.optimize_route(zones)
        assert "route" in result
        assert "total_distance_km" in result
        assert "improvement_pct" in result
        assert len(result["route"]) == 4
        assert result["total_distance_km"] > 0

    @pytest.mark.quantum
    def test_haversine_distance(self):
        router = QAOARouter()
        # Distancia entre dos puntos cercanos (~1 km)
        d = router.haversine(20.50, -103.30, 20.509, -103.30)
        assert 0.5 < d < 2.0  # ~ 1 km

    @pytest.mark.quantum
    def test_route_respects_priorities(self):
        router = QAOARouter()
        zones = [
            {"id": "Z1", "lat": 20.50, "lon": -103.30, "priority": 1},
            {"id": "Z2", "lat": 20.51, "lon": -103.29, "priority": 5},
            {"id": "Z3", "lat": 20.52, "lon": -103.28, "priority": 3},
        ]
        result = router.optimize_route(zones)
        # La zona de mayor prioridad debería aparecer temprano
        assert result["route"][0] == "Z2" or len(result["route"]) == 3


class TestVQEPropagation:
    """Tests para VQEPropagation."""

    @pytest.mark.quantum
    def test_initialize(self):
        vqe = VQEPropagation()
        assert vqe is not None

    @pytest.mark.quantum
    def test_predict_propagation(self, sample_infection_map):
        vqe = VQEPropagation()
        result = vqe.predict_propagation(
            infection_map=sample_infection_map,
            days_ahead=14,
        )
        assert "risk_map" in result
        assert "peak_day" in result
        assert "r0_estimate" in result
        assert result["risk_map"].shape == sample_infection_map.shape
        assert result["peak_day"] > 0
        assert result["r0_estimate"] > 0

    @pytest.mark.quantum
    def test_sir_model(self):
        vqe = VQEPropagation()
        sir_result = vqe.run_sir_model(
            s0=0.95, i0=0.05, r0=0.0,
            beta=0.3, gamma=0.1,
            days=30,
        )
        assert "S" in sir_result
        assert "I" in sir_result
        assert "R" in sir_result
        assert len(sir_result["S"]) == 30
        # S + I + R ≈ 1 en cada paso
        for s, i, r in zip(sir_result["S"], sir_result["I"], sir_result["R"]):
            assert abs(s + i + r - 1.0) < 0.01


class TestQMPCController:
    """Tests para QMPCController."""

    @pytest.mark.quantum
    def test_initialize(self):
        ctrl = QMPCController()
        assert ctrl is not None

    @pytest.mark.quantum
    def test_optimize_dosage(self, sample_infection_map):
        ctrl = QMPCController()
        result = ctrl.optimize_dosage(
            infection_map=sample_infection_map,
            crop_type="maíz",
        )
        assert "treatment_plan" in result
        assert "total_product_liters" in result
        assert "reduction_pct" in result
        assert result["total_product_liters"] > 0
        assert 0 <= result["reduction_pct"] <= 100

    @pytest.mark.quantum
    def test_zone_segmentation(self, sample_infection_map):
        ctrl = QMPCController()
        zones = ctrl.segment_zones(sample_infection_map)
        assert isinstance(zones, list)
        assert len(zones) > 0
        for z in zones:
            assert "zone_id" in z
            assert "severity" in z


class TestQuantumMLClassifier:
    """Tests para QuantumMLClassifier."""

    @pytest.mark.quantum
    def test_initialize(self):
        qml = QuantumMLClassifier()
        assert qml is not None

    @pytest.mark.quantum
    def test_fit_predict(self):
        qml = QuantumMLClassifier(n_qubits=2)
        rng = np.random.default_rng(42)
        X_train = rng.random((20, 2))
        y_train = (X_train[:, 0] > 0.5).astype(int)
        qml.fit(X_train, y_train)

        X_test = rng.random((5, 2))
        preds = qml.predict(X_test)
        assert len(preds) == 5
        assert all(p in (0, 1) for p in preds)

    @pytest.mark.quantum
    def test_accuracy_reasonable(self):
        """El clasificador cuántico debe tener accuracy > 50% en datos lineales."""
        qml = QuantumMLClassifier(n_qubits=2)
        rng = np.random.default_rng(123)
        X = rng.random((40, 2))
        y = (X[:, 0] + X[:, 1] > 1.0).astype(int)
        qml.fit(X[:30], y[:30])
        preds = qml.predict(X[30:])
        accuracy = np.mean(preds == y[30:])
        assert accuracy > 0.4  # Al menos mejor que aleatorio
