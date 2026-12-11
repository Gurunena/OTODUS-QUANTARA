"""Circuit resource metrics: depth, gate counts, width.

OTODUS QUANTARA - quantum-engine-0

Purpose: record what each ansatz actually costs to execute, so that an
accuracy comparison between ansatze is accompanied by their price. A
hardware-efficient circuit that matches UCCSD accuracy at three times the
depth has not matched it in any useful sense.

Limitations:
  * Depth and gate counts are reported for the circuit **as written**, before
    any hardware-specific transpilation. A real device with limited
    connectivity and a restricted gate set would need more gates, often many
    more. These numbers are a lower bound, not a hardware estimate.
  * Two-qubit gate count is the figure that matters most on near-term
    hardware, so it is extracted separately.
"""

import pennylane as qml


TWO_QUBIT_GATES = frozenset({
    "CNOT", "CZ", "CY", "SWAP", "ISWAP", "CRX", "CRY", "CRZ", "CRot",
    "ControlledPhaseShift", "IsingXX", "IsingYY", "IsingZZ",
})

# Excitation gates act on 2 or 4 wires and are not native hardware gates;
# counted separately rather than lumped in with CNOTs.
EXCITATION_GATES = frozenset({
    "SingleExcitation", "DoubleExcitation",
})


def circuit_metrics(qnode, parameters, parameter_count: int) -> dict:
    """Resource summary for one QNode at one parameter setting."""

    specs = qml.specs(qnode)(parameters)

    resources = specs.resources

    gate_types = dict(resources.gate_types)

    two_qubit = sum(
        count for name, count in gate_types.items()
        if name in TWO_QUBIT_GATES
    )

    excitation = sum(
        count for name, count in gate_types.items()
        if name in EXCITATION_GATES
    )

    return {
        "qubits": int(specs.num_device_wires),
        "depth": int(resources.depth),
        "total_gates": int(resources.num_gates),
        "two_qubit_gates": int(two_qubit),
        "excitation_gates": int(excitation),
        "gate_types": {str(k): int(v) for k, v in sorted(gate_types.items())},
        "parameter_count": int(parameter_count),
        "device": str(specs.device_name),
        "shots": specs.shots if specs.shots else None,
    }


if __name__ == "__main__":

    import sys
    from pathlib import Path

    import numpy as np
    from pennylane import numpy as pnp

    ENGINE_ROOT = Path(__file__).resolve().parents[1]

    for folder in ("chemistry", "hamiltonian", "simulators", "circuits"):
        sys.path.insert(0, str(ENGINE_ROOT / folder))

    from molecular_geometry import h2_geometry
    from molecular_hamiltonian import build_mapped_hamiltonian
    from statevector_simulator import statevector_device
    from ansatz import (
        HARDWARE_EFFICIENT,
        UCCSD_STYLE,
        make_ansatz,
    )
    from circuit_builder import build_energy_node

    hamiltonian, qubits = build_mapped_hamiltonian(
        h2_geometry(), "jordan_wigner"
    )

    hf_state = qml.qchem.hf_state(2, qubits)
    device = statevector_device(qubits)

    print("OTODUS QUANTARA - quantum-engine-0")
    print("Circuit metrics")
    print("=" * 70)

    configurations = [(UCCSD_STYLE, 0)] + [
        (HARDWARE_EFFICIENT, depth) for depth in (1, 2, 3)
    ]

    for name, depth in configurations:

        apply_ansatz, count, label = make_ansatz(
            name, qubits, hf_state, depth=depth
        )

        node = build_energy_node(hamiltonian, apply_ansatz, device)

        metrics = circuit_metrics(
            node, pnp.array(np.zeros(count), requires_grad=True), count
        )

        print(
            f"{label:42s} params={metrics['parameter_count']:2d} "
            f"depth={metrics['depth']:2d} gates={metrics['total_gates']:2d} "
            f"2q={metrics['two_qubit_gates']:2d}"
        )
