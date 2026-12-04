
import pandas as pd
from pathlib import Path
from rdkit import Chem

# ==========================================
# OTODUS MolLM - Duplicate Structure Audit
# ==========================================

possible_paths = [
    Path("datasets/raw/delaney-processed.csv"),
    Path("datasets/raw/delaney-processed.csv"),
]

DATASET_PATH = next(
    (path for path in possible_paths if path.exists()),
    None
)

if DATASET_PATH is None:
    raise FileNotFoundError(
        "Could not find delaney-processed.csv"
    )

TARGET = "measured log solubility in mols per litre"

df = pd.read_csv(DATASET_PATH)

# Generate canonical SMILES
def canonicalize(smiles):
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    return Chem.MolToSmiles(
        mol,
        canonical=True
    )

df["canonical_smiles"] = df["smiles"].apply(canonicalize)

# Identify duplicated structures
duplicates = df[
    df.duplicated(
        subset=["canonical_smiles"],
        keep=False
    )
].copy()

print("=" * 55)
print("OTODUS MolLM - Duplicate Structure Audit")
print("=" * 55)

print("\nTotal duplicate rows:", len(duplicates))

if duplicates.empty:
    print("No duplicate structures found.")

else:
    print("\nDUPLICATE STRUCTURES")
    print("-" * 55)

    for structure, group in duplicates.groupby(
        "canonical_smiles"
    ):

        print("\nCanonical SMILES:", structure)

        print(
            "Compound IDs:",
            group["Compound ID"].tolist()
        )

        values = group[TARGET].tolist()

        print("Measured solubility:", values)

        print(
            "Target difference:",
            max(values) - min(values)
        )

    summary = duplicates.groupby(
        "canonical_smiles"
    ).agg(
        duplicate_count=("canonical_smiles", "size"),
        target_mean=(TARGET, "mean"),
        target_min=(TARGET, "min"),
        target_max=(TARGET, "max")
    ).reset_index()

    output_dir = Path(
        "experiments/EXP-0003-duplicate-audit/results"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    duplicates.to_csv(
        output_dir / "duplicate_rows.csv",
        index=False
    )

    summary.to_csv(
        output_dir / "duplicate_summary.csv",
        index=False
    )

    print("\nSaved duplicate audit results.")

print("\nDuplicate audit completed!")
