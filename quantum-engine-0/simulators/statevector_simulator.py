"""Exact statevector simulation devices.

OTODUS QUANTARA - quantum-engine-0

Provides the simulator every QEXP-0003 run executes on: an **exact** statevector
device with no sampling. Expectation values are computed by contracting the
full state, not by measuring shots, so the only error present is
floating-point.

Purpose: isolate optimiser behaviour from measurement noise. If a VQE run fails
to reach the reference energy here, the cause is the ansatz or the optimiser,
never statistics.

Limitations:
  * This is a classical simulation. A 4-qubit state is 16 complex numbers;
    the entire problem is diagonalised exactly in microseconds by `numpy`.
    Nothing measured on this device says anything about quantum hardware,
    runtime advantage, or noise resilience.
  * Memory is 2**qubits complex128 for the state, which is trivial here but
    grows exponentially. See ASSESSMENT.md for the per-qubit table.
  * Shot noise is deliberately absent. It is QEXP-0004's subject.
"""

import pennylane as qml


PREFERRED_DEVICE = "lightning.qubit"
FALLBACK_DEVICE = "default.qubit"


def available_device_name(preferred: str = PREFERRED_DEVICE) -> str:
    """Return the fastest exact statevector device available."""

    try:
        qml.device(preferred, wires=1)
        return preferred
    except Exception:  # noqa: BLE001 - any plugin failure falls back
        return FALLBACK_DEVICE


def statevector_device(qubits: int, name: str = None):
    """Create an exact, shot-free statevector device.

    `shots=None` is the explicit statement that expectation values are
    analytic. Any device returned by this function must never be given a shot
    budget; sampling belongs to a different experiment.
    """

    device_name = name or available_device_name()

    device = qml.device(device_name, wires=qubits, shots=None)

    if getattr(device, "shots", None):
        raise RuntimeError(
            f"Device {device_name} reports shots={device.shots}; "
            f"QEXP-0003 requires exact expectation values."
        )

    return device


def device_description(device) -> dict:
    """JSON-serialisable description for experiment artifacts."""

    return {
        "name": getattr(device, "name", str(device)),
        "wires": len(device.wires),
        "shots": None,
        "exact": True,
        "simulation": "classical statevector",
    }


if __name__ == "__main__":

    print("OTODUS QUANTARA - quantum-engine-0")
    print("Statevector simulator")
    print("=" * 50)

    print("preferred available:", available_device_name())

    device = statevector_device(4)

    print("device:", device_description(device))
