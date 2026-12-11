"""Convergence tracking and stopping criteria.

OTODUS QUANTARA - quantum-engine-0

Purpose: record the full optimisation trace and decide when to stop, using a
criterion fixed before the run rather than a glance at the result. Keeping the
trace matters because a converged energy says nothing about *how* it was
reached; a run that plateaus for 300 iterations then drops is a different
object from one that descends smoothly, even with the same final number.

The stopping rule is on the change in energy between iterations, not on
distance to the reference energy. Stopping when close to the known answer
would be selecting on the answer, which is precisely the bias corrected in
EXP-0015 on the classical side.

Limitation: an energy-change criterion cannot distinguish a converged
optimum from a flat region of the landscape. A run that stalls on a plateau
and one that has genuinely converged both stop here, and are separated only
afterwards by comparing with the reference.
"""


class ConvergenceTracker:
    """Collects the optimisation trace and applies the stopping rule."""

    def __init__(self, energy_tolerance: float, max_iterations: int):

        self.energy_tolerance = energy_tolerance
        self.max_iterations = max_iterations

        self.energies = []
        self.deltas = []

        self.converged = False
        self.stop_reason = "not started"

    def record(self, energy: float) -> bool:
        """Append an energy and report whether the run should stop."""

        energy = float(energy)

        if self.energies:
            delta = abs(energy - self.energies[-1])
        else:
            delta = float("inf")

        self.energies.append(energy)
        self.deltas.append(delta)

        if delta < self.energy_tolerance:
            self.converged = True
            self.stop_reason = (
                f"energy change {delta:.3e} below tolerance "
                f"{self.energy_tolerance:.0e}"
            )
            return True

        if len(self.energies) >= self.max_iterations:
            self.converged = False
            self.stop_reason = (
                f"reached max_iterations={self.max_iterations} without "
                f"meeting the energy-change tolerance"
            )
            return True

        return False

    @property
    def iterations(self) -> int:
        return len(self.energies)

    @property
    def final_energy(self) -> float:
        return self.energies[-1] if self.energies else float("nan")

    def trace_rows(self, **context) -> list:
        """Trace as flat rows, ready for a CSV."""

        return [
            {
                **context,
                "iteration": index,
                "energy": energy,
                "energy_change": delta if delta != float("inf") else None,
            }
            for index, (energy, delta) in enumerate(
                zip(self.energies, self.deltas)
            )
        ]

    def summary(self) -> dict:
        return {
            "iterations": self.iterations,
            "converged": self.converged,
            "stop_reason": self.stop_reason,
            "final_energy": self.final_energy,
            "initial_energy": (
                self.energies[0] if self.energies else float("nan")
            ),
            "final_energy_change": (
                self.deltas[-1] if self.deltas
                and self.deltas[-1] != float("inf") else None
            ),
        }


def classify_run(
    final_energy: float,
    reference_energy: float,
    chemical_accuracy: float = 1.6e-3,
) -> dict:
    """Label a run by its distance from the reference energy."""

    error = abs(final_energy - reference_energy)

    if error < 1e-8:
        quality = "exact"
    elif error < chemical_accuracy:
        quality = "chemical_accuracy"
    else:
        quality = "stalled"

    return {
        "absolute_error": float(error),
        "reached_chemical_accuracy": bool(error < chemical_accuracy),
        "reached_1e-8": bool(error < 1e-8),
        "quality": quality,
    }


if __name__ == "__main__":

    print("OTODUS QUANTARA - quantum-engine-0")
    print("Convergence tracking")
    print("=" * 56)

    tracker = ConvergenceTracker(energy_tolerance=1e-8, max_iterations=10)

    for energy in (-1.0, -1.1, -1.13, -1.1373, -1.1373, -1.1373):
        if tracker.record(energy):
            break

    print("summary:", tracker.summary())
    print("classify:", classify_run(tracker.final_energy, -1.1373060360))
