"""Variational ansatz definitions.

OTODUS QUANTARA - quantum-engine-0

Two families, chosen to contrast a physically motivated ansatz with a
structurally agnostic one.

UCCSD-style
-----------
Hartree-Fock reference followed by the single and double excitations that
connect occupied to virtual spin-orbitals, implemented with PennyLane's
`SingleExcitation` and `DoubleExcitation` gates.

Purpose: every gate conserves particle number and spin, so the state is
confined to the physical 2-electron sector by construction. For H2 in a
minimal basis the single double-excitation already spans the exact ground
state, so convergence to FCI is expected rather than hoped for.

Limitations: the parameter count grows as O(N^4) in orbitals. These are
individual excitation gates, not a Trotterised UCCSD unitary, so the name is
"UCCSD-style" rather than UCCSD.

Hardware-efficient
------------------
Layers of `RY` rotations on every qubit followed by a CNOT ladder.

Purpose: shallow and expressible with gates a device natively supports, and a
control that shows what chemical structure actually buys.

Limitations: it does **not** conserve particle number or spin. A converged
state may sit outside the 2-electron sector, where its energy is physically
meaningless even when numerically low. Every run using it must have its
electron number checked, which is why `vqe/energy_estimation.py` reports
sector occupancy for every final state. It is also the ansatz family where
barren plateaus appear as depth and width grow.
"""

import numpy as np
import pennylane as qml

from pennylane import numpy as pnp


UCCSD_STYLE = "uccsd_style"
HARDWARE_EFFICIENT = "hardware_efficient"

# H2 / STO-3G, 2 electrons in 4 spin-orbitals: one double, two singles.
H2_DOUBLE_EXCITATIONS = ((0, 1, 2, 3),)
H2_SINGLE_EXCITATIONS = ((0, 2), (1, 3))


def uccsd_style_parameter_count() -> int:
    return len(H2_DOUBLE_EXCITATIONS) + len(H2_SINGLE_EXCITATIONS)


def hardware_efficient_parameter_count(qubits: int, depth: int) -> int:
    return qubits * depth


def apply_uccsd_style(parameters, hf_state, qubits: int):
    """HF reference, then one double and two single excitations."""

    qml.BasisState(hf_state, wires=range(qubits))

    index = 0

    for wires in H2_DOUBLE_EXCITATIONS:
        qml.DoubleExcitation(parameters[index], wires=list(wires))
        index += 1

    for wires in H2_SINGLE_EXCITATIONS:
        qml.SingleExcitation(parameters[index], wires=list(wires))
        index += 1


def apply_hardware_efficient(parameters, hf_state, qubits: int, depth: int):
    """HF reference, then `depth` layers of RY rotations plus a CNOT ladder."""

    qml.BasisState(hf_state, wires=range(qubits))

    index = 0

    for _ in range(depth):

        for wire in range(qubits):
            qml.RY(parameters[index], wires=wire)
            index += 1

        for wire in range(qubits - 1):
            qml.CNOT(wires=[wire, wire + 1])


def make_ansatz(name: str, qubits: int, hf_state, depth: int = 1):
    """Return `(apply_function, parameter_count, label)` for an ansatz."""

    if name == UCCSD_STYLE:

        count = uccsd_style_parameter_count()

        def apply(parameters):
            apply_uccsd_style(parameters, hf_state, qubits)

        return apply, count, "UCCSD-style (1 double + 2 singles)"

    if name == HARDWARE_EFFICIENT:

        count = hardware_efficient_parameter_count(qubits, depth)

        def apply(parameters):
            apply_hardware_efficient(parameters, hf_state, qubits, depth)

        return apply, count, f"Hardware-efficient RY+CNOT, depth {depth}"

    raise ValueError(
        f"Unknown ansatz {name!r}; expected {UCCSD_STYLE!r} or "
        f"{HARDWARE_EFFICIENT!r}."
    )


# ----------------------------------------------------------------------
# Initial parameters
# ----------------------------------------------------------------------

ZERO_INIT = "zero"
SMALL_RANDOM_INIT = "small_random"
UNIFORM_RANDOM_INIT = "uniform_random"

SMALL_RANDOM_SCALE = 0.1


def initial_parameters(scheme: str, count: int, seed: int):
    """Generate starting parameters.

    `zero` starts exactly at the Hartree-Fock state for the UCCSD-style
    ansatz, since every excitation angle is zero. That is the most favourable
    possible start and is reported separately from the random ones so it
    cannot flatter the distribution.
    """

    if scheme == ZERO_INIT:
        values = np.zeros(count, dtype=float)

    elif scheme == SMALL_RANDOM_INIT:
        generator = np.random.default_rng(seed)
        values = generator.normal(0.0, SMALL_RANDOM_SCALE, size=count)

    elif scheme == UNIFORM_RANDOM_INIT:
        generator = np.random.default_rng(seed)
        values = generator.uniform(-np.pi, np.pi, size=count)

    else:
        raise ValueError(f"Unknown initialisation scheme {scheme!r}.")

    return pnp.array(values, requires_grad=True)


if __name__ == "__main__":

    print("OTODUS QUANTARA - quantum-engine-0")
    print("Variational ansatze")
    print("=" * 56)

    print("UCCSD-style parameters          :",
          uccsd_style_parameter_count())

    for depth in (1, 2, 3):
        print(f"Hardware-efficient depth {depth} params:",
              hardware_efficient_parameter_count(4, depth))

    print("\nInitialisation schemes:")
    for scheme in (ZERO_INIT, SMALL_RANDOM_INIT, UNIFORM_RANDOM_INIT):
        values = initial_parameters(scheme, 3, seed=42)
        print(f"  {scheme:15s} {np.round(np.array(values), 6)}")
