"""Assemble QNodes from an ansatz, a Hamiltonian and a device.

OTODUS QUANTARA - quantum-engine-0

Two QNodes are built per configuration from the *same* ansatz function:

  * an energy node returning `qml.expval(H)`, which the optimiser minimises
  * a state node returning `qml.state()`, used after convergence to measure
    electron number and spin

Building both from one ansatz function guarantees the state that is checked
for sector occupancy is the state whose energy was reported. Constructing them
separately would allow the two to drift apart, which is the sort of silent
mismatch this engine is built to avoid.

Limitation: the state node is only usable on a statevector simulator. On
hardware or a sampling device, `qml.state()` is unavailable and sector
occupancy would have to be estimated from measurements, with its own
uncertainty.
"""

import pennylane as qml


def build_energy_node(hamiltonian, apply_ansatz, device):
    """QNode returning the expectation value of the Hamiltonian."""

    @qml.qnode(device)
    def energy(parameters):
        apply_ansatz(parameters)
        return qml.expval(hamiltonian)

    return energy


def build_state_node(apply_ansatz, device):
    """QNode returning the full statevector produced by the same ansatz."""

    @qml.qnode(device)
    def state(parameters):
        apply_ansatz(parameters)
        return qml.state()

    return state


def build_counting_energy_node(hamiltonian, apply_ansatz, device):
    """Energy node that counts how many times it is evaluated.

    Returns `(callable, counter)` where `counter` is a one-element list whose
    first entry is the evaluation count. Circuit evaluations, not wall time,
    are the portable cost metric for a variational algorithm, and wall time on
    a laptop is not comparable to anything.
    """

    energy = build_energy_node(hamiltonian, apply_ansatz, device)

    counter = [0]

    def counted(parameters):
        counter[0] += 1
        return energy(parameters)

    return counted, counter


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
    from ansatz import UCCSD_STYLE, make_ansatz

    hamiltonian, qubits = build_mapped_hamiltonian(
        h2_geometry(), "jordan_wigner"
    )

    hf_state = qml.qchem.hf_state(2, qubits)

    apply_ansatz, count, label = make_ansatz(UCCSD_STYLE, qubits, hf_state)

    device = statevector_device(qubits)

    energy = build_energy_node(hamiltonian, apply_ansatz, device)
    state = build_state_node(apply_ansatz, device)

    parameters = pnp.array(np.zeros(count), requires_grad=True)

    print("OTODUS QUANTARA - quantum-engine-0")
    print("Circuit builder")
    print("=" * 56)

    print("ansatz     :", label)
    print("parameters :", count)
    print("E at zero  : %.12f Ha (should equal E_HF)" % float(
        energy(parameters)
    ))
    print("state norm :", float(
        np.linalg.norm(np.asarray(state(parameters)))
    ))
