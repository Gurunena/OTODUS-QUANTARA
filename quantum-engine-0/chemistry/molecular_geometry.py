"""Molecular geometry with an explicit, enforced unit.

OTODUS QUANTARA - quantum-engine-0

The quantum-chemistry stack in PennyLane expects nuclear coordinates in
**Bohr**. Angstrom values passed straight through are accepted silently and
produce a different molecule. For H2 at 0.735, the measured consequence is:

    0.735 Angstrom, correctly converted  ->  E0 = -1.13730604 Ha
    0.735 passed as if it were Bohr      ->  E0 = -0.89062904 Ha

That is an error of 0.247 Ha, roughly 154x chemical accuracy (1.6 mHa), with
no warning raised anywhere. This module exists so that mistake cannot reach a
Hamiltonian builder: geometries carry their unit as data, the engine boundary
asserts Angstrom, and conversion to Bohr happens exactly once, here.
"""

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np


# CODATA-consistent conversion used throughout the engine.
ANGSTROM_TO_BOHR = 1.8897261254578281

ANGSTROM = "angstrom"
BOHR = "bohr"

SUPPORTED_UNITS = (ANGSTROM, BOHR)

# Plausibility window for a diatomic bond length, in Angstrom. Wide enough for
# stretched-geometry dissociation scans, tight enough to catch nonsense.
MIN_BOND_LENGTH_ANGSTROM = 0.20
MAX_BOND_LENGTH_ANGSTROM = 5.00


class GeometryUnitError(AssertionError):
    """Raised when a geometry is not declared in Angstrom at the boundary.

    Subclasses AssertionError so that it satisfies both `pytest.raises(
    AssertionError)` and explicit `except GeometryUnitError` handling.
    """


@dataclass(frozen=True)
class MolecularGeometry:
    """An immutable nuclear geometry that knows its own unit.

    Attributes
    ----------
    symbols
        Element symbols, one per atom.
    coordinates
        Shape (n_atoms, 3) array of nuclear positions, in `unit`.
    unit
        Either "angstrom" or "bohr". Never inferred.
    charge
        Total molecular charge.
    multiplicity
        Spin multiplicity; 1 for a closed-shell singlet.
    label
        Human-readable identifier recorded in experiment artifacts.
    """

    symbols: Tuple[str, ...]
    coordinates: np.ndarray
    unit: str
    charge: int = 0
    multiplicity: int = 1
    label: str = ""

    def __post_init__(self):

        if self.unit not in SUPPORTED_UNITS:
            raise ValueError(
                f"Unknown unit {self.unit!r}; expected one of {SUPPORTED_UNITS}."
            )

        coordinates = np.asarray(self.coordinates, dtype=np.float64)

        if coordinates.ndim != 2 or coordinates.shape[1] != 3:
            raise ValueError(
                f"Coordinates must have shape (n_atoms, 3), got "
                f"{coordinates.shape}."
            )

        if len(self.symbols) != coordinates.shape[0]:
            raise ValueError(
                f"Symbol count {len(self.symbols)} does not match atom count "
                f"{coordinates.shape[0]}."
            )

        if not np.isfinite(coordinates).all():
            raise ValueError("Coordinates contain non-finite values.")

        # Normalise stored representation without breaking frozen semantics.
        object.__setattr__(self, "coordinates", coordinates)
        object.__setattr__(self, "symbols", tuple(self.symbols))

    # ------------------------------------------------------------------
    # Unit enforcement
    # ------------------------------------------------------------------

    def require_angstrom(self) -> "MolecularGeometry":
        """Assert this geometry is declared in Angstrom.

        Every entry point that builds a Hamiltonian calls this first. A
        geometry declared in Bohr is rejected rather than converted, because
        a Bohr-valued array reaching the builder is the exact failure this
        engine is guarding against: silently wrong energies, not a crash.
        """

        if self.unit != ANGSTROM:
            raise GeometryUnitError(
                f"Geometry {self.label or '<unlabelled>'} is declared in "
                f"{self.unit!r}, but this engine requires Angstrom at the "
                f"boundary. Passing Bohr-valued coordinates through as if "
                f"they were Angstrom (or vice versa) changes the molecule "
                f"silently: for H2, 0.735 treated as Bohr gives "
                f"E0 = -0.89062904 Ha instead of -1.13730604 Ha, an error of "
                f"0.247 Ha (~154x chemical accuracy). Build the geometry with "
                f"unit='angstrom' and let to_bohr() convert it."
            )

        return self

    def to_bohr(self) -> np.ndarray:
        """Return coordinates in Bohr, converting exactly once."""

        self.require_angstrom()

        return self.coordinates * ANGSTROM_TO_BOHR

    # ------------------------------------------------------------------
    # Geometric helpers
    # ------------------------------------------------------------------

    def bond_length(self, i: int = 0, j: int = 1) -> float:
        """Distance between two atoms, in this geometry's own unit."""

        return float(
            np.linalg.norm(self.coordinates[i] - self.coordinates[j])
        )

    @property
    def n_atoms(self) -> int:
        return self.coordinates.shape[0]

    @property
    def n_electrons(self) -> int:
        """Electron count from nuclear charges, minus the molecular charge."""

        atomic_numbers = {
            "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5,
            "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
        }

        try:
            total = sum(atomic_numbers[symbol] for symbol in self.symbols)
        except KeyError as error:
            raise ValueError(
                f"No atomic number recorded for element {error.args[0]!r}."
            ) from error

        return total - self.charge

    def as_record(self) -> dict:
        """JSON-serialisable description for experiment artifacts."""

        return {
            "label": self.label,
            "symbols": list(self.symbols),
            "coordinates": self.coordinates.tolist(),
            "unit": self.unit,
            "charge": self.charge,
            "multiplicity": self.multiplicity,
            "n_atoms": self.n_atoms,
            "n_electrons": self.n_electrons,
            "bond_length": self.bond_length() if self.n_atoms >= 2 else None,
            "angstrom_to_bohr": ANGSTROM_TO_BOHR,
        }


# ----------------------------------------------------------------------
# Factories
# ----------------------------------------------------------------------

H2_EQUILIBRIUM_BOND_LENGTH_ANGSTROM = 0.735


def h2_geometry(
    bond_length_angstrom: float = H2_EQUILIBRIUM_BOND_LENGTH_ANGSTROM,
    unit: str = ANGSTROM,
) -> MolecularGeometry:
    """Build an H2 geometry along the z axis.

    Parameters
    ----------
    bond_length_angstrom
        Internuclear separation. Default 0.735, the near-equilibrium value.
    unit
        Declared unit. Defaults to Angstrom. Passing BOHR here is permitted at
        construction so that the guard in `require_angstrom` can be exercised
        by the unit-trap test, but such a geometry cannot reach a Hamiltonian.
    """

    if unit == ANGSTROM:

        if not (
            MIN_BOND_LENGTH_ANGSTROM
            <= bond_length_angstrom
            <= MAX_BOND_LENGTH_ANGSTROM
        ):
            raise ValueError(
                f"H-H separation {bond_length_angstrom} Angstrom is outside "
                f"the plausibility window "
                f"[{MIN_BOND_LENGTH_ANGSTROM}, {MAX_BOND_LENGTH_ANGSTROM}]."
            )

    coordinates = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, float(bond_length_angstrom)],
        ],
        dtype=np.float64,
    )

    return MolecularGeometry(
        symbols=("H", "H"),
        coordinates=coordinates,
        unit=unit,
        charge=0,
        multiplicity=1,
        label=f"H2 (d={bond_length_angstrom} {unit})",
    )


def bohr_trap_geometry(
    value: float = H2_EQUILIBRIUM_BOND_LENGTH_ANGSTROM,
) -> MolecularGeometry:
    """The mistake this module exists to prevent, as a constructible object.

    Returns an H2 geometry whose coordinates are the Angstrom numbers but
    whose declared unit is Bohr. Any attempt to use it must raise
    `GeometryUnitError`. Used only by the unit-trap test.
    """

    return h2_geometry(bond_length_angstrom=value, unit=BOHR)


if __name__ == "__main__":

    geometry = h2_geometry()

    print("OTODUS QUANTARA - quantum-engine-0")
    print("Molecular geometry")
    print("=" * 50)

    print("label           :", geometry.label)
    print("symbols         :", geometry.symbols)
    print("unit            :", geometry.unit)
    print("bond length     :", geometry.bond_length(), "Angstrom")
    print("electrons       :", geometry.n_electrons)
    print("coordinates (A) :\n", geometry.coordinates)
    print("coordinates (a0):\n", geometry.to_bohr())

    print("\nUnit guard check:")

    try:
        bohr_trap_geometry().to_bohr()
    except GeometryUnitError as error:
        print("  GeometryUnitError raised as expected.")
        print("  ", str(error).split(". ")[0] + ".")
