
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

import numpy as np

# Configure Morgan fingerprint generator
generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=2048
)


def generate_fingerprint(smiles):
    molecule = Chem.MolFromSmiles(smiles)

    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    fingerprint = generator.GetFingerprint(molecule)
    array = np.asarray(fingerprint, dtype=int)

    return fingerprint, array


def inspect_fingerprint(fingerprint, array, name):

    active_positions = np.flatnonzero(array)

    print("\nFINGERPRINT INSPECTION")
    print("=" * 40)

    print("Molecule:", name)
    print("Fingerprint length:", len(array))
    print("Active bits:", len(active_positions))
    print("Inactive bits:", len(array) - len(active_positions))

    print("Active bit positions:")
    print(active_positions.tolist())

    print("Bit density:",
          len(active_positions) / len(array))

    print("Fingerprint sparsity:",
          1 - len(active_positions) / len(array))



if __name__ == "__main__":

    molecules = {
        "Ethanol": "CCO",
        "Acetic acid": "CC(=O)O",
        "Benzene": "c1ccccc1"
    }

    fingerprints = {}

    for name, smiles in molecules.items():

        fingerprint, array = generate_fingerprint(smiles)

        fingerprints[name] = fingerprint

        print("\nMolecule:", name)
        print("SMILES:", smiles)
        print("Fingerprint dimensions:", len(array))
        print("Active bits:", np.count_nonzero(array))
        print("First 30 bits:", array[:30])

    # Compare molecular similarity
    print("\nMOLECULAR SIMILARITY")
    print("=" * 40)

    names = list(fingerprints.keys())

    for i in range(len(names)):
        for j in range(i + 1, len(names)):

            similarity = DataStructs.TanimotoSimilarity(
                fingerprints[names[i]],
                fingerprints[names[j]]
            )

            print(
                f"{names[i]} vs {names[j]}: "
                f"{similarity:.4f}"
            )
    