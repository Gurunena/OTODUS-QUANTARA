
from rdkit import Chem
from rdkit.Chem import Descriptors

import numpy as np


# Selected 2D molecular descriptors
DESCRIPTOR_NAMES = [
    "MolWt",
    "HeavyAtomMolWt",
    "ExactMolWt",
    "NumValenceElectrons",
    "NumRadicalElectrons",
    "HeavyAtomCount",
    "NHOHCount",
    "NOCount",
    "NumHAcceptors",
    "NumHDonors",
    "NumHeteroatoms",
    "NumRotatableBonds",
    "RingCount",
    "NumAromaticRings",
    "NumAliphaticRings",
    "NumSaturatedRings",
    "NumAromaticHeterocycles",
    "NumAromaticCarbocycles",
    "NumAliphaticHeterocycles",
    "NumAliphaticCarbocycles",
    "FractionCSP3",
    "MolLogP",
    "TPSA",
    "LabuteASA",
    "BertzCT",
    "BalabanJ",
    "Chi0v",
    "Chi1v",
    "HallKierAlpha",
    "Kappa1",
    "Kappa2",
    "Kappa3"
]


def generate_descriptors(smiles):

    molecule = Chem.MolFromSmiles(smiles)

    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    descriptor_values = {}

    for name in DESCRIPTOR_NAMES:

        descriptor_function = getattr(Descriptors, name)

        value = descriptor_function(molecule)

        descriptor_values[name] = float(value)

    return descriptor_values


def descriptor_array(smiles):

    descriptors = generate_descriptors(smiles)

    values = np.array(
        list(descriptors.values()),
        dtype=np.float64
    )

    return values


def inspect_descriptors(smiles, name):

    descriptors = generate_descriptors(smiles)

    print("\nMOLECULAR DESCRIPTOR INSPECTION")
    print("=" * 50)

    print("Molecule:", name)
    print("Number of descriptors:", len(descriptors))

    for descriptor, value in descriptors.items():

        print(f"{descriptor:30s}: {value:.6f}")


if __name__ == "__main__":

    molecules = {
        "Ethanol": "CCO",
        "Acetic acid": "CC(=O)O",
        "Benzene": "c1ccccc1"
    }

    for name, smiles in molecules.items():

        inspect_descriptors(smiles, name)

        values = descriptor_array(smiles)

        print("\nDescriptor vector shape:", values.shape)
