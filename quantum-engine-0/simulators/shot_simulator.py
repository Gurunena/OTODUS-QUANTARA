"""Finite-shot simulator device.

OTODUS QUANTARA - quantum-engine-0

Purpose: sample measurement outcomes from an otherwise perfect quantum state,
so that an energy estimate carries the statistical error a real experiment
would have. This is the only error source introduced here.

**What this is not.** This is a NOISELESS-HARDWARE shot-noise simulation. The
state preparation is exact: there is no decoherence, no gate infidelity, no
readout error, no crosstalk, no qubit loss and no connectivity constraint. A
real device adds all of those, and they do not shrink as the shot count grows
the way sampling error does. Results here are therefore an optimistic bound on
hardware behaviour, not a prediction of it.

The device is explicitly seeded. Shot noise that cannot be reproduced cannot
be debugged, and an unseeded sampler would make every check in QEXP-0004
unrepeatable.
"""

import pennylane as qml


SHOT_DEVICE = "lightning.qubit"


def shot_device(qubits: int, seed: int, name: str = SHOT_DEVICE):
    """A seeded sampling device.

    Shots are not set here. They are attached per measurement group when the
    tapes are built, because the shot budget is split across the Pauli groups
    and each group gets its own allocation.
    """

    return qml.device(name, wires=qubits, seed=seed)


def device_description(device, shots_per_group: int, groups: int) -> dict:
    """JSON-serialisable description for experiment artifacts."""

    return {
        "name": getattr(device, "name", str(device)),
        "wires": len(device.wires),
        "measurement_groups": groups,
        "shots_per_group": shots_per_group,
        "shots_per_energy_evaluation": (
            None if shots_per_group is None else shots_per_group * groups
        ),
        "exact": shots_per_group is None,
        "simulation": "classical statevector with sampled measurements",
        "hardware_noise_model": None,
    }


if __name__ == "__main__":

    print("OTODUS QUANTARA - quantum-engine-0")
    print("Finite-shot simulator")
    print("=" * 56)

    device = shot_device(4, seed=1234)

    print("device:", device_description(device, 2000, 5))

    print("\nSeeding check: two devices with the same seed are independent")
    print("objects, so each run must create its own device to be")
    print("reproducible. See tests/test_qexp0004.py.")
