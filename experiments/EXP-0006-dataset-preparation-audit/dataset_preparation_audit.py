
from pathlib import Path
import random

import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

# ==========================================
# EXP-0006: Dataset Preparation and Leakage Audit
# ==========================================

SEED = 42
SPLIT_RATIOS = {
    "train": 0.80,
    "validation": 0.10,
    "test": 0.10
}

TARGET_COLUMN = "measured log solubility in mols per litre"

possible_paths = [
    Path("datasets/raw/delaney-processed.csv"),
    Path("datasets/raw/delaney-processed.csv")
]

DATASET_PATH = next(
    (p for p in possible_paths if p.exists()),
    None
)

if DATASET_PATH is None:
    raise FileNotFoundError(
        "Cannot find delaney-processed.csv"
    )

OUTPUT_DIR = Path(
    "experiments/EXP-0006-dataset-preparation-audit"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATASET_PATH)

required = ["Compound ID", "smiles", TARGET_COLUMN]

for column in required:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

# ==========================================
# 1. Molecular representations
# ==========================================

def get_molecular_information(smiles):

    mol = Chem.MolFromSmiles(str(smiles))

    if mol is None:
        return None, None

    canonical = Chem.MolToSmiles(
        mol,
        canonical=True,
        isomericSmiles=True
    )

    scaffold = MurckoScaffold.MurckoScaffoldSmiles(
        mol=mol,
        includeChirality=True
    )

    return canonical, scaffold


canonical_values = []
scaffold_values = []

for smiles in df["smiles"]:

    canonical, scaffold = get_molecular_information(smiles)

    canonical_values.append(canonical)
    scaffold_values.append(scaffold)

df["canonical_smiles"] = canonical_values
df["scaffold"] = scaffold_values

df[TARGET_COLUMN] = pd.to_numeric(
    df[TARGET_COLUMN],
    errors="coerce"
)

# Exclude invalid structures or missing targets from split candidates.
# The original dataset remains unchanged.
valid_df = df.dropna(
    subset=["canonical_smiles", TARGET_COLUMN]
).copy()

valid_df["scaffold"] = valid_df["scaffold"].fillna("")

print("\n" + "=" * 60)
print("OTODUS QUANTARA - EXP-0006")
print("DATASET PREPARATION AND LEAKAGE AUDIT")
print("=" * 60)

print("\nTotal original records:", len(df))
print("Valid modelling records:", len(valid_df))
print("Invalid/missing records:", len(df) - len(valid_df))

# ==========================================
# 2. Create group identifiers
# ==========================================

# Identical canonical structures must stay together.
valid_df["molecule_group"] = (
    "MOLECULE::" + valid_df["canonical_smiles"]
)

# Cyclic molecules are grouped by scaffold.
# Acyclic molecules are grouped by canonical SMILES,
# not by their shared empty scaffold.
def make_scaffold_group(row):

    if row["scaffold"]:
        return "SCAFFOLD::" + row["scaffold"]

    return "ACYCLIC::" + row["canonical_smiles"]


valid_df["scaffold_group"] = valid_df.apply(
    make_scaffold_group,
    axis=1
)

print("\nUnique canonical molecular structures:",
      valid_df["canonical_smiles"].nunique())

print("Unique non-empty scaffolds:",
      valid_df.loc[
          valid_df["scaffold"] != "",
          "scaffold"
      ].nunique())

print("Acyclic molecular records:",
      int((valid_df["scaffold"] == "").sum()))

print("Unique molecular groups:",
      valid_df["molecule_group"].nunique())

print("Unique scaffold-aware groups:",
      valid_df["scaffold_group"].nunique())

# ==========================================
# 3. Random row split
# ==========================================

def random_row_split(data, seed=42):

    indices = list(data.index)

    rng = random.Random(seed)
    rng.shuffle(indices)

    n = len(indices)
    train_end = int(n * 0.80)
    validation_end = int(n * 0.90)

    assignments = {}

    for idx in indices[:train_end]:
        assignments[idx] = "train"

    for idx in indices[train_end:validation_end]:
        assignments[idx] = "validation"

    for idx in indices[validation_end:]:
        assignments[idx] = "test"

    return pd.Series(assignments)


# ==========================================
# 4. Group-aware split
# ==========================================

def grouped_split(data, group_column, seed=42):

    group_sizes = (
        data.groupby(group_column)
        .size()
        .to_dict()
    )

    groups = list(group_sizes.keys())

    rng = random.Random(seed)
    rng.shuffle(groups)

    # Process larger groups first.
    groups.sort(
        key=lambda group: group_sizes[group],
        reverse=True
    )

    n = len(data)

    targets = {
        name: ratio * n
        for name, ratio in SPLIT_RATIOS.items()
    }

    counts = {
        "train": 0,
        "validation": 0,
        "test": 0
    }

    group_assignments = {}

    for group in groups:

        size = group_sizes[group]

        # Assign the group to the split that produces
        # the smallest total squared deviation.
        scores = {}

        for split in targets:

            scores[split] = sum(
                (
                    counts[name]
                    + (size if name == split else 0)
                    - targets[name]
                ) ** 2
                for name in targets
            )

        best_split = min(
            scores,
            key=scores.get
        )

        group_assignments[group] = best_split
        counts[best_split] += size

    return data[group_column].map(group_assignments)


# ==========================================
# 5. Generate three split candidates
# ==========================================

valid_df["random_row_split"] = random_row_split(
    valid_df,
    SEED
)

valid_df["molecular_group_split"] = grouped_split(
    valid_df,
    "molecule_group",
    SEED
)

valid_df["scaffold_group_split"] = grouped_split(
    valid_df,
    "scaffold_group",
    SEED
)

# ==========================================
# 6. Leakage measurements
# ==========================================

def calculate_leakage(data, split_column):

    train = data[data[split_column] == "train"]
    validation = data[data[split_column] == "validation"]
    test = data[data[split_column] == "test"]

    train_molecules = set(train["canonical_smiles"])
    validation_molecules = set(validation["canonical_smiles"])
    test_molecules = set(test["canonical_smiles"])

    train_scaffolds = set(
        train.loc[train["scaffold"] != "", "scaffold"]
    )
    validation_scaffolds = set(
        validation.loc[validation["scaffold"] != "", "scaffold"]
    )
    test_scaffolds = set(
        test.loc[test["scaffold"] != "", "scaffold"]
    )

    molecule_overlap = (
        len(train_molecules & validation_molecules)
        + len(train_molecules & test_molecules)
        + len(validation_molecules & test_molecules)
    )

    scaffold_overlap = (
        len(train_scaffolds & validation_scaffolds)
        + len(train_scaffolds & test_scaffolds)
        + len(validation_scaffolds & test_scaffolds)
    )

    return {
        "split_strategy": split_column,
        "train_records": len(train),
        "validation_records": len(validation),
        "test_records": len(test),
        "molecular_overlap_pairs": molecule_overlap,
        "scaffold_overlap_pairs": scaffold_overlap
    }


summaries = []

for split_column in [
    "random_row_split",
    "molecular_group_split",
    "scaffold_group_split"
]:

    summaries.append(
        calculate_leakage(valid_df, split_column)
    )

summary_df = pd.DataFrame(summaries)

# ==========================================
# 7. Save experiment outputs
# ==========================================

manifest_columns = [
    "Compound ID",
    "smiles",
    "canonical_smiles",
    "scaffold",
    "molecule_group",
    "scaffold_group",
    TARGET_COLUMN,
    "random_row_split",
    "molecular_group_split",
    "scaffold_group_split"
]

valid_df[manifest_columns].to_csv(
    OUTPUT_DIR / "provisional_split_manifest.csv",
    index=False
)

summary_df.to_csv(
    OUTPUT_DIR / "split_leakage_summary.csv",
    index=False
)

# ==========================================
# 8. Print results
# ==========================================

print("\nSPLIT COMPARISON")

print(summary_df.to_string(index=False))

print("\nTARGET DISTRIBUTION")

for split_column in [
    "random_row_split",
    "molecular_group_split",
    "scaffold_group_split"
]:

    print("\n", split_column)

    print(
        valid_df.groupby(split_column)[TARGET_COLUMN]
        .agg(["count", "mean", "std", "min", "max"])
        .round(4)
        .to_string()
    )

print("\nSAVED OUTPUTS")

print(
    OUTPUT_DIR / "provisional_split_manifest.csv"
)

print(
    OUTPUT_DIR / "split_leakage_summary.csv"
)

print("\nOriginal dataset was not modified.")
print("These are provisional split candidates.")
print("\nEXP-0006 completed!")
