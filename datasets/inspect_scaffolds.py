
import pandas as pd

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from collections import Counter

# ==========================================
# OTODUS MolLM
# Molecular Scaffold Analysis
# ==========================================

DATASET_PATH = "datasets/raw/delaney-processed.csv"

# Load dataset
df = pd.read_csv(DATASET_PATH)

print("=" * 55)
print("OTODUS MolLM - Molecular Scaffold Analysis")
print("=" * 55)

# ==========================================
# 1. Analyse canonical molecular structures
# ==========================================

canonical_smiles = []

for smiles in df["smiles"]:
    mol = Chem.MolFromSmiles(smiles)

    if mol is not None:
        canonical = Chem.MolToSmiles(
            mol,
            canonical=True
        )
        canonical_smiles.append(canonical)

    else:
        canonical_smiles.append(None)

df["canonical_smiles"] = canonical_smiles

valid_structures = df["canonical_smiles"].dropna()

unique_structures = valid_structures.nunique()

duplicate_count = (
    len(valid_structures) - unique_structures
)

# ==========================================
# 2. Extract Bemis-Murcko scaffolds
# ==========================================

scaffolds = []

for smiles in df["smiles"]:

    mol = Chem.MolFromSmiles(smiles)

    scaffold = MurckoScaffold.GetScaffoldForMol(mol)

    scaffold_smiles = Chem.MolToSmiles(
        scaffold,
        canonical=True
    )

    scaffolds.append(scaffold_smiles)

df["scaffold"] = scaffolds

# ==========================================
# 3. Scaffold statistics
# ==========================================

scaffold_counts = Counter(scaffolds)

unique_scaffolds = len(scaffold_counts)

acyclic_count = scaffold_counts.get("", 0)

# ==========================================
# 4. Display results
# ==========================================

print("\nDATASET STATISTICS")
print("-" * 55)

print("Total molecules:", len(df))

print("Unique molecular structures:", unique_structures)

print("Duplicate molecular structures:", duplicate_count)

print("Unique scaffolds:", unique_scaffolds)

print("Acyclic molecules:", acyclic_count)

print(
    "Molecules with non-empty scaffolds:",
    len(df) - acyclic_count
)

# ==========================================
# 5. Most common scaffolds
# ==========================================

print("\nTOP 10 MOLECULAR SCAFFOLDS")
print("-" * 55)

for index, (scaffold, count) in enumerate(
    scaffold_counts.most_common(10),
    start=1
):

    display_scaffold = scaffold if scaffold else "[ACYCLIC]"

    print(
        f"{index}. {display_scaffold} | "
        f"Molecules: {count}"
    )

# ==========================================
# 6. Save analysis results
# ==========================================

df.to_csv(
    "datasets/scaffold_analysis.csv",
    index=False
)

print("\nSaved: datasets/scaffold_analysis.csv")

print("\nScaffold analysis completed!")
