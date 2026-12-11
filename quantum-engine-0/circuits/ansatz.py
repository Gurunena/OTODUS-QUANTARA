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
UCCSD_TIED = "uccsd_tied"
UCCSD_TIED_PLAIN = "uccsd_tied_plain"
HARDWARE_EFFICIENT = "hardware_efficient"

# H2 / STO-3G, 2 electrons in 4 spin-orbitals: one double, two singles.
H2_DOUBLE_EXCITATIONS = ((0, 1, 2, 3),)
H2_SINGLE_EXCITATIONS = ((0, 2), (1, 3))

# The same two single excitations written for `FermionicSingleExcitation`,
# which needs the full ascending wire range so it can place the
# Jordan-Wigner parity string on the wires in between. 0 -> 2 therefore
# occupies wires (0, 1, 2) and 1 -> 3 occupies (1, 2, 3).
H2_FERMIONIC_SINGLE_WIRES = ((0, 1, 2), (1, 2, 3))


def uccsd_style_parameter_count() -> int:
    return len(H2_DOUBLE_EXCITATIONS) + len(H2_SINGLE_EXCITATIONS)


def uccsd_tied_parameter_count() -> int:
    """One amplitude for the double, one shared by both singles."""

    return len(H2_DOUBLE_EXCITATIONS) + 1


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


def apply_uccsd_tied(parameters, hf_state, qubits: int):
    """Singlet-adapted UCCSD-style: 2 parameters, exactly spin-pure.

    Two things are needed to make the state a spin eigenfunction, and
    QEXP-0004 established that only having both works.

    1. TIE THE AMPLITUDES. The two single excitations are 0->2 on alpha and
       1->3 on beta. With independent amplitudes, theta_alpha != theta_beta
       is an open-shell state that is not an eigenfunction of S^2.

    2. USE THE PARITY STRING. `qml.SingleExcitation` is a bare Givens
       rotation on its two wires. It is the Jordan-Wigner image of a
       fermionic excitation only when those wires are adjacent; for 0->2 and
       1->3 there is an intervening spin-orbital, and the Z string on it is
       missing. `qml.FermionicSingleExcitation` includes it.

    Tying alone is not enough: with `SingleExcitation` and equal amplitudes
    the state still carries <S^2> of order 1e-1 (measured in QEXP-0004's
    spin-adaptation diagnostic, which is why `UCCSD_TIED_PLAIN` exists). With
    both fixes <S^2> is zero to machine precision at EVERY parameter value,
    not only at the optimum - which is what matters once shot noise means no
    run ever sits exactly at the optimum.

    Limitation: the tie is correct for a closed-shell singlet ground state.
    It is wrong for a triplet or any open-shell target, and it removes the
    freedom needed to describe spin-broken solutions, which are sometimes the
    physically correct answer at stretched geometries.
    """

    qml.BasisState(hf_state, wires=range(qubits))

    index = 0

    for wires in H2_DOUBLE_EXCITATIONS:
        qml.DoubleExcitation(parameters[index], wires=list(wires))
        index += 1

    for wires in H2_FERMIONIC_SINGLE_WIRES:
        qml.FermionicSingleExcitation(parameters[index], wires=list(wires))


def apply_uccsd_tied_plain(parameters, hf_state, qubits: int):
    """Tied amplitudes WITHOUT the parity string. A diagnostic, not a fix.

    Identical to `apply_uccsd_tied` except that it uses the bare
    `SingleExcitation` Givens rotation. It exists so QEXP-0004 can separate
    the two causes of spin contamination by measurement rather than by
    argument: comparing this against `UCCSD_TIED` isolates the parity string,
    and comparing it against `UCCSD_STYLE` at equal amplitudes isolates the
    tie. Do not use it to produce energies.
    """

    qml.BasisState(hf_state, wires=range(qubits))

    index = 0

    for wires in H2_DOUBLE_EXCITATIONS:
        qml.DoubleExcitation(parameters[index], wires=list(wires))
        index += 1

    for wires in H2_SINGLE_EXCITATIONS:
        qml.SingleExcitation(parameters[index], wires=list(wires))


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

    if name == UCCSD_TIED:

        count = uccsd_tied_parameter_count()

        def apply(parameters):
            apply_uccsd_tied(parameters, hf_state, qubits)

        return apply, count, "UCCSD tied singles, singlet-adapted (2 params)"

    if name == UCCSD_TIED_PLAIN:

        count = uccsd_tied_parameter_count()

        def apply(parameters):
            apply_uccsd_tied_plain(parameters, hf_state, qubits)

        return apply, count, "UCCSD tied singles, no parity string (2 params)"

    if name == HARDWARE_EFFICIENT:

        count = hardware_efficient_parameter_count(qubits, depth)

        def apply(parameters):
            apply_hardware_efficient(parameters, hf_state, qubits, depth)

        return apply, count, f"Hardware-efficient RY+CNOT, depth {depth}"

    raise ValueError(
        f"Unknown ansatz {name!r}; expected one of {UCCSD_STYLE!r}, "
        f"{UCCSD_TIED!r} or {HARDWARE_EFFICIENT!r}."
    )


# ----------------------------------------------------------------------
# Gate-level view, for shot-based parameter-shift gradients (QEXP-0004)
# ----------------------------------------------------------------------
#
# A shot-based gradient cannot use autodiff: it has to be assembled from
# shifted energy evaluations. The parameter-shift rule shifts the argument of
# ONE GATE at a time, so an ansatz where a free parameter feeds several gates
# (the tied variant) cannot be differentiated by shifting the free parameter.
#
# The fix is to carry two parameter vectors and a linear map between them:
#
#     gate_parameters = FREE_TO_GATE @ free_parameters
#
# so that, by the chain rule,
#
#     dE/d(free_j) = sum_i FREE_TO_GATE[i, j] * dE/d(gate_i)
#
# and each dE/d(gate_i) is an ordinary single-gate parameter-shift sum. For
# the untied ansatze the map is the identity and this reduces to the usual
# case, so one code path serves all of them.

GATE_DOUBLE_EXCITATION = "DoubleExcitation"
GATE_SINGLE_EXCITATION = "SingleExcitation"
GATE_FERMIONIC_SINGLE_EXCITATION = "FermionicSingleExcitation"
GATE_RY = "RY"

# Example instances, used only to read PennyLane's own parameter frequencies
# so the shift rules are never hand-copied into this file.
_EXAMPLE_GATES = {
    GATE_DOUBLE_EXCITATION: qml.DoubleExcitation(0.0, wires=[0, 1, 2, 3]),
    GATE_SINGLE_EXCITATION: qml.SingleExcitation(0.0, wires=[0, 1]),
    GATE_FERMIONIC_SINGLE_EXCITATION: qml.FermionicSingleExcitation(
        0.0, wires=[0, 1, 2]
    ),
    GATE_RY: qml.RY(0.0, wires=0),
}


def gate_shift_rule(gate_kind: str) -> np.ndarray:
    """PennyLane's exact shift rule for one gate kind, as (coeff, shift) rows.

    `SingleExcitation` and `DoubleExcitation` have parameter frequencies
    (1/2, 1), so they need the FOUR-term rule, not the two-term rule that
    applies to `RY`. Using the two-term rule on them would give a wrong
    gradient that still looks plausible, so the rule is read from PennyLane
    rather than written out here.
    """

    if gate_kind not in _EXAMPLE_GATES:
        raise ValueError(f"No shift rule registered for gate {gate_kind!r}.")

    frequencies = _EXAMPLE_GATES[gate_kind].parameter_frequencies[0]

    return np.array(qml.gradients.generate_shift_rule(frequencies), dtype=float)


def gate_level_ansatz(name: str, qubits: int, hf_state, depth: int = 1):
    """Return the gate-level description of an ansatz.

    Gives `(apply_from_gate_parameters, gate_kinds, free_to_gate, label)`.
    `free_to_gate` has shape (n_gate_parameters, n_free_parameters).
    """

    if name in (UCCSD_STYLE, UCCSD_TIED, UCCSD_TIED_PLAIN):

        # free = [double, shared_single] for the tied variants
        tied_map = np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ])

        if name == UCCSD_TIED:
            single_gate = GATE_FERMIONIC_SINGLE_EXCITATION
            free_to_gate = tied_map
        elif name == UCCSD_TIED_PLAIN:
            single_gate = GATE_SINGLE_EXCITATION
            free_to_gate = tied_map
        else:
            single_gate = GATE_SINGLE_EXCITATION
            free_to_gate = np.eye(3)

        gate_kinds = (
            [GATE_DOUBLE_EXCITATION] * len(H2_DOUBLE_EXCITATIONS)
            + [single_gate] * len(H2_SINGLE_EXCITATIONS)
        )

        # The gate-level circuit always takes one parameter per gate, so the
        # tied variants are applied through their untied gate layout and the
        # tie lives entirely in `free_to_gate`. That keeps one code path for
        # the parameter-shift gradient.
        def apply(gate_parameters):
            qml.BasisState(hf_state, wires=range(qubits))

            index = 0

            for wires in H2_DOUBLE_EXCITATIONS:
                qml.DoubleExcitation(gate_parameters[index],
                                     wires=list(wires))
                index += 1

            if single_gate == GATE_FERMIONIC_SINGLE_EXCITATION:
                for wires in H2_FERMIONIC_SINGLE_WIRES:
                    qml.FermionicSingleExcitation(
                        gate_parameters[index], wires=list(wires)
                    )
                    index += 1
            else:
                for wires in H2_SINGLE_EXCITATIONS:
                    qml.SingleExcitation(gate_parameters[index],
                                         wires=list(wires))
                    index += 1

        return apply, gate_kinds, free_to_gate, make_ansatz(
            name, qubits, hf_state
        )[2]

    if name == HARDWARE_EFFICIENT:

        count = hardware_efficient_parameter_count(qubits, depth)

        gate_kinds = [GATE_RY] * count

        def apply(gate_parameters):
            apply_hardware_efficient(gate_parameters, hf_state, qubits, depth)

        return (
            apply,
            gate_kinds,
            np.eye(count),
            f"Hardware-efficient RY+CNOT, depth {depth}",
        )

    raise ValueError(f"Unknown ansatz {name!r}.")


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
