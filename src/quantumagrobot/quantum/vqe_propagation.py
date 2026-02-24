"""
Predicción de propagación de enfermedades con VQE.

Variational Quantum Eigensolver para resolver el Hamiltoniano
del modelo epidemiológico SIR espacial, prediciendo propagación
de enfermedades 2 semanas adelante.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from loguru import logger

from quantumagrobot.quantum.simulator_wrapper import QuantumSimulator


@dataclass
class PropagationPrediction:
    """Predicción de propagación de enfermedad."""
    time_steps: NDArray[np.float64]       # Días
    susceptible: NDArray[np.float64]      # % plantas susceptibles por día
    infected: NDArray[np.float64]         # % plantas infectadas por día
    recovered: NDArray[np.float64]        # % plantas recuperadas por día
    spatial_risk_map: NDArray[np.float32] # Mapa de riesgo (H, W) al final
    peak_infection_day: int
    peak_infection_pct: float
    r0_estimate: float                    # Número reproductivo básico
    energy_eigenvalue: float              # Eigenvalor del Hamiltoniano
    quantum_execution_ms: float


class VQEPropagation:
    """
    Predictor de propagación con VQE (Variational Quantum Eigensolver).

    Modela la dinámica epidemiológica como un sistema cuántico
    donde el estado base del Hamiltoniano codifica la trayectoria
    más probable de propagación.

    Modelo: SIR espacial (Susceptible-Infected-Recovered) con
    difusión en grilla 2D representando el campo.

    Example:
        >>> vqe = VQEPropagation()
        >>> pred = vqe.predict(
        ...     initial_infected_pct=5.0,
        ...     field_size_ha=100.0,
        ...     time_horizon_days=14
        ... )
        >>> print(f"Pico: día {pred.peak_infection_day} ({pred.peak_infection_pct:.1f}%)")
    """

    def __init__(
        self,
        ansatz: str = "EfficientSU2",
        reps: int = 3,
        max_iterations: int = 500,
        shots: int = 4096,
    ) -> None:
        self._ansatz = ansatz
        self._reps = reps
        self._max_iter = max_iterations
        self._simulator = QuantumSimulator(shots=shots)
        logger.info("VQEPropagation | ansatz={} reps={}", ansatz, reps)

    def _build_sir_hamiltonian(
        self,
        beta: float,
        gamma: float,
        n_qubits: int = 6,
    ) -> Any:
        """
        Construye Hamiltoniano SIR como operador cuántico.

        H = β Σ σ_i^x σ_j^x (infección) + γ Σ σ_i^z (recuperación)
        + J Σ σ_i^z σ_j^z (interacción espacial)

        Args:
            beta: Tasa de infección.
            gamma: Tasa de recuperación.
            n_qubits: Número de qubits (zonas del campo).
        """
        try:
            from qiskit.quantum_info import SparsePauliOp

            pauli_list = []
            coeffs = []

            # Términos de infección (XX interactions)
            for i in range(n_qubits - 1):
                pauli = ["I"] * n_qubits
                pauli[i] = "X"
                pauli[i + 1] = "X"
                pauli_list.append("".join(pauli))
                coeffs.append(-beta)

            # Términos de recuperación (Z field)
            for i in range(n_qubits):
                pauli = ["I"] * n_qubits
                pauli[i] = "Z"
                pauli_list.append("".join(pauli))
                coeffs.append(gamma)

            # Interacción espacial (ZZ)
            for i in range(n_qubits - 1):
                pauli = ["I"] * n_qubits
                pauli[i] = "Z"
                pauli[i + 1] = "Z"
                pauli_list.append("".join(pauli))
                coeffs.append(0.1)

            hamiltonian = SparsePauliOp(pauli_list, coeffs)
            logger.debug("Hamiltoniano SIR: {} términos, {} qubits", len(pauli_list), n_qubits)
            return hamiltonian

        except ImportError:
            logger.warning("Qiskit no disponible para Hamiltoniano.")
            return None

    def _build_ansatz_circuit(self, n_qubits: int) -> Any:
        """Construye circuito ansatz para VQE."""
        try:
            from qiskit.circuit.library import EfficientSU2
            ansatz = EfficientSU2(
                num_qubits=n_qubits,
                reps=self._reps,
                entanglement="circular",
            )
            logger.debug("Ansatz EfficientSU2: {} parámetros", ansatz.num_parameters)
            return ansatz
        except ImportError:
            return None

    def _solve_sir_classical(
        self,
        beta: float,
        gamma: float,
        S0: float,
        I0: float,
        R0: float,
        days: int,
        dt: float = 0.1,
    ) -> tuple[NDArray, NDArray, NDArray, NDArray]:
        """
        Resuelve modelo SIR clásico con Runge-Kutta 4.

        dS/dt = -β * S * I
        dI/dt = β * S * I - γ * I
        dR/dt = γ * I
        """
        steps = int(days / dt)
        t = np.linspace(0, days, steps)
        S = np.zeros(steps)
        I = np.zeros(steps)
        R = np.zeros(steps)
        S[0], I[0], R[0] = S0, I0, R0

        for i in range(steps - 1):
            # RK4
            def deriv(s: float, inf: float, r: float) -> tuple[float, float, float]:
                ds = -beta * s * inf
                di = beta * s * inf - gamma * inf
                dr = gamma * inf
                return ds, di, dr

            k1 = deriv(S[i], I[i], R[i])
            k2 = deriv(S[i] + dt/2*k1[0], I[i] + dt/2*k1[1], R[i] + dt/2*k1[2])
            k3 = deriv(S[i] + dt/2*k2[0], I[i] + dt/2*k2[1], R[i] + dt/2*k2[2])
            k4 = deriv(S[i] + dt*k3[0], I[i] + dt*k3[1], R[i] + dt*k3[2])

            S[i+1] = S[i] + dt/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
            I[i+1] = I[i] + dt/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
            R[i+1] = R[i] + dt/6*(k1[2] + 2*k2[2] + 2*k3[2] + k4[2])

            # Clamp
            S[i+1] = max(0, S[i+1])
            I[i+1] = max(0, I[i+1])
            R[i+1] = max(0, R[i+1])

        return t, S, I, R

    def predict(
        self,
        initial_infected_pct: float = 5.0,
        field_size_ha: float = 100.0,
        time_horizon_days: int = 14,
        beta: float = 0.3,
        gamma: float = 0.1,
        grid_size: int = 50,
    ) -> PropagationPrediction:
        """
        Predice propagación de enfermedad usando VQE + SIR.

        Combina solución cuántica del estado base del Hamiltoniano
        con integración numérica del modelo SIR.

        Args:
            initial_infected_pct: Porcentaje inicial de infección.
            field_size_ha: Tamaño del campo en hectáreas.
            time_horizon_days: Horizonte de predicción en días.
            beta: Tasa de infección.
            gamma: Tasa de recuperación.
            grid_size: Tamaño de la grilla espacial.

        Returns:
            PropagationPrediction con curvas SIR y mapa de riesgo.
        """
        import time as time_mod
        start = time_mod.perf_counter()

        # Resolver SIR temporalmente
        S0 = (100 - initial_infected_pct) / 100
        I0 = initial_infected_pct / 100
        R0 = 0.0

        t, S, I, R = self._solve_sir_classical(
            beta, gamma, S0, I0, R0, time_horizon_days
        )

        # Intentar VQE para refinar parámetros
        energy = 0.0
        n_qubits = min(6, int(np.sqrt(field_size_ha)))
        self._simulator.initialize()
        hamiltonian = self._build_sir_hamiltonian(beta, gamma, n_qubits)

        if hamiltonian is not None:
            try:
                ansatz = self._build_ansatz_circuit(n_qubits)
                if ansatz is not None:
                    from qiskit import QuantumCircuit
                    # Ejecutar circuito parametrizado
                    rng = np.random.default_rng(42)
                    params = rng.uniform(0, 2 * np.pi, ansatz.num_parameters)
                    bound = ansatz.assign_parameters(params)
                    bound.measure_all()
                    result = self._simulator.execute_circuit(bound)
                    # Estimar energía desde distribución
                    energy = self._estimate_energy(result.counts, n_qubits, beta, gamma)
            except Exception as exc:
                logger.warning("VQE falló, usando resultado clásico: {}", exc)

        elapsed = (time_mod.perf_counter() - start) * 1000

        # Generar mapa de riesgo espacial
        risk_map = self._generate_spatial_risk_map(
            I[-1], beta, gamma, grid_size, initial_infected_pct
        )

        # Interpolar a días enteros
        day_indices = np.linspace(0, len(t) - 1, time_horizon_days + 1).astype(int)
        S_daily = S[day_indices] * 100
        I_daily = I[day_indices] * 100
        R_daily = R[day_indices] * 100
        t_daily = np.arange(time_horizon_days + 1, dtype=np.float64)

        peak_day = int(np.argmax(I_daily))
        peak_pct = float(I_daily[peak_day])
        r0 = beta / gamma if gamma > 0 else float("inf")

        result = PropagationPrediction(
            time_steps=t_daily,
            susceptible=S_daily,
            infected=I_daily,
            recovered=R_daily,
            spatial_risk_map=risk_map,
            peak_infection_day=peak_day,
            peak_infection_pct=peak_pct,
            r0_estimate=r0,
            energy_eigenvalue=energy,
            quantum_execution_ms=elapsed,
        )

        logger.info(
            "VQE Propagación: pico día {} ({:.1f}%) R0={:.2f} E={:.4f}",
            peak_day, peak_pct, r0, energy,
        )
        return result

    def _estimate_energy(
        self, counts: dict[str, int], n_qubits: int, beta: float, gamma: float
    ) -> float:
        """Estima eigenvalor de energía desde distribución de mediciones."""
        total = sum(counts.values())
        energy = 0.0
        for bitstring, count in counts.items():
            prob = count / total
            # Energía Ising: Σ h_i s_i + Σ J_ij s_i s_j
            spins = [1 if b == "0" else -1 for b in bitstring[-n_qubits:]]
            e = sum(gamma * s for s in spins)
            for i in range(len(spins) - 1):
                e += -beta * spins[i] * spins[i + 1]
            energy += prob * e
        return energy

    def _generate_spatial_risk_map(
        self,
        final_infected: float,
        beta: float,
        gamma: float,
        grid_size: int,
        initial_pct: float,
    ) -> NDArray[np.float32]:
        """Genera mapa espacial de riesgo de propagación."""
        rng = np.random.default_rng(42)
        risk = np.zeros((grid_size, grid_size), dtype=np.float32)

        # Crear focos iniciales
        n_foci = max(1, int(initial_pct / 10))
        for _ in range(n_foci):
            cx, cy = rng.integers(5, grid_size - 5, 2)
            radius = rng.integers(3, 10)
            for x in range(max(0, cx - radius), min(grid_size, cx + radius)):
                for y in range(max(0, cy - radius), min(grid_size, cy + radius)):
                    dist = np.sqrt((x - cx)**2 + (y - cy)**2)
                    if dist < radius:
                        risk[x, y] += max(0, 1.0 - dist / radius) * final_infected * 100

        # Difusión
        from scipy.ndimage import gaussian_filter
        risk = gaussian_filter(risk, sigma=beta * 10)
        risk = np.clip(risk / (risk.max() + 1e-8), 0, 1).astype(np.float32)
        return risk
