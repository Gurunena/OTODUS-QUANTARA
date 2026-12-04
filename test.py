
import sys
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase

print("=" * 50)
print("OTODUS MolLM-0 | Environment Diagnostics")
print("=" * 50)

print("Python:", sys.version)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("RDKit:", rdBase.rdkitVersion)

# First molecular structure
smiles = "CCO"

molecule = Chem.MolFromSmiles(smiles)

if molecule is not None:
    print("\nMolecular processing: SUCCESS")
    print("SMILES:", smiles)
    print("Canonical SMILES:", Chem.MolToSmiles(molecule))
    print("Number of atoms:", molecule.GetNumAtoms())
    print("Number of bonds:", molecule.GetNumBonds())
else:
    print("\nMolecular processing: FAILED")

print("\nOTODUS MolLM-0 initialization check complete.")
