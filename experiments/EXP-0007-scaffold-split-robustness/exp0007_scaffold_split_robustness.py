
from pathlib import Path
import numpy as np
import pandas as pd

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


# ============================================================
# EXP-0007: SCAFFOLD SPLIT ROBUSTNESS AND FINALIZATION
# ============================================================

PROJECT_ROOT = Path(r"C:\OTODUS-QUANTARA")

DATASET_PATHS = [
    PROJECT_ROOT / "datasets" / "raw" / "delaney-processed.csv",
    PROJECT_ROOT / "dataset" / "raw" / "delaney-processed.csv",
]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "EXP-0007-scaffold-split-robustness"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 7, 21, 123, 2026]

TRAIN_RATIO = 0.80
VALIDATION_RATIO = 0.10
TEST_RATIO = 0.10

TARGET_COLUMN = "measured log solubility in mols per litre"
SMILES_COLUMN = "smiles"
ID_COLUMN = "Compound ID"


# ============================================================
# 1. LOAD DATASET
# ============================================================

dataset_path = next(
    (path for path in DATASET_PATHS if path.exists()),
    None
)

if dataset_path is None:
    raise FileNotFoundError(
        "Could not find delaney-processed.csv in either "
        "datasets/raw or dataset/raw."
    )

df = pd.read_csv(dataset_path)

print("=" * 65)
print("EXP-0007: SCAFFOLD SPLIT ROBUSTNESS")
print("=" * 65)

print(f"Dataset: {dataset_path}")
print(f"Original records: {len(df)}")


# ============================================================
# 2. VALIDATE MOLECULES AND CREATE GROUPS
# ============================================================

records = []

for index, row in df.iterrows():

    smiles = row[SMILES_COLUMN]
    target = row[TARGET_COLUMN]

    if pd.isna(smiles) or pd.isna(target):
        raise ValueError(
            f"Missing SMILES or target at row {index}"
        )

    mol = Chem.MolFromSmiles(str(smiles))

    if mol is None:
        raise ValueError(
            f"Invalid SMILES at row {index}: {smiles}"
        )

    canonical_smiles = Chem.MolToSmiles(
        mol,
        canonical=True,
        isomericSmiles=True
    )

    scaffold_mol = MurckoScaffold.GetScaffoldForMol(mol)
    scaffold_smiles = Chem.MolToSmiles(
        scaffold_mol,
        canonical=True
    )

    if scaffold_smiles:
        group_key = f"SCAFFOLD::{scaffold_smiles}"
        group_type = "cyclic_scaffold"
    else:
        group_key = f"ACYCLIC::{canonical_smiles}"
        group_type = "acyclic_structure"

    records.append({
        "original_index": index,
        "compound_id": row[ID_COLUMN],
        "smiles": smiles,
        "canonical_smiles": canonical_smiles,
        "scaffold_smiles": scaffold_smiles,
        "group_key": group_key,
        "group_type": group_type,
        "target": float(target),
    })

data = pd.DataFrame(records)

print(f"Validated records: {len(data)}")
print(
    "Unique canonical structures:",
    data["canonical_smiles"].nunique()
)
print(
    "Unique non-empty scaffolds:",
    data.loc[
        data["scaffold_smiles"] != "",
        "scaffold_smiles"
    ].nunique()
)
print("Unique scaffold-aware groups:", data["group_key"].nunique())


# ============================================================
# 3. CREATE REPRODUCIBLE GROUP SPLIT
# ============================================================

def create_scaffold_split(dataframe, seed):

    rng = np.random.default_rng(seed)

    proportions = np.array([
        TRAIN_RATIO,
        VALIDATION_RATIO,
        TEST_RATIO
    ])

    split_names = ["train", "validation", "test"]

    groups = (
        dataframe.groupby("group_key")
        .size()
        .reset_index(name="group_size")
    )

    groups["tie_break"] = rng.random(len(groups))

    # Large groups are assigned first.
    groups = groups.sort_values(
        ["group_size", "tie_break"],
        ascending=[False, True]
    ).reset_index(drop=True)

    total_records = len(dataframe)
    target_sizes = proportions * total_records

    current_sizes = np.zeros(3, dtype=int)
    assignments = {}

    for _, group in groups.iterrows():

        group_key = group["group_key"]
        group_size = int(group["group_size"])

        candidate_scores = []

        for split_index in range(3):

            candidate_sizes = current_sizes.copy()
            candidate_sizes[split_index] += group_size

            score = np.sum(
                ((candidate_sizes - target_sizes) / target_sizes) ** 2
            )

            candidate_scores.append(score)

        best_split = int(np.argmin(candidate_scores))

        assignments[group_key] = split_names[best_split]
        current_sizes[best_split] += group_size

    result = dataframe.copy()

    result["split"] = result["group_key"].map(assignments)
    result["seed"] = seed

    return result


# ============================================================
# 4. VALIDATE SPLIT LEAKAGE
# ============================================================

def calculate_overlap(split_data):

    split_names = ["train", "validation", "test"]

    molecular_sets = {}
    scaffold_sets = {}

    for split_name in split_names:

        subset = split_data[
            split_data["split"] == split_name
        ]

        molecular_sets[split_name] = set(
            subset["canonical_smiles"]
        )

        scaffold_sets[split_name] = set(
            subset.loc[
                subset["scaffold_smiles"] != "",
                "scaffold_smiles"
            ]
        )

    molecular_overlap = 0
    scaffold_overlap = 0

    pairs = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test")
    ]

    for first, second in pairs:

        molecular_overlap += len(
            molecular_sets[first] & molecular_sets[second]
        )

        scaffold_overlap += len(
            scaffold_sets[first] & scaffold_sets[second]
        )

    return molecular_overlap, scaffold_overlap


# ============================================================
# 5. RUN MULTIPLE SEEDS
# ============================================================

all_assignments = []
summary_records = []

for seed in SEEDS:

    print("\n" + "-" * 65)
    print(f"Running seed: {seed}")

    split_data = create_scaffold_split(data, seed)

    molecular_overlap, scaffold_overlap = calculate_overlap(
        split_data
    )

    for split_name in ["train", "validation", "test"]:

        subset = split_data[
            split_data["split"] == split_name
        ]

        summary_records.append({
            "seed": seed,
            "split": split_name,
            "records": len(subset),
            "percentage": len(subset) / len(data) * 100,
            "target_mean": subset["target"].mean(),
            "target_std": subset["target"].std(),
            "target_min": subset["target"].min(),
            "target_max": subset["target"].max(),
            "unique_groups": subset["group_key"].nunique(),
        })

        print(
            f"{split_name:12s} "
            f"{len(subset):4d} records "
            f"({len(subset) / len(data) * 100:.2f}%)"
        )

    # Verify that no group was divided between splits.
    groups_per_split = (
        split_data.groupby("group_key")["split"].nunique()
    )

    groups_are_intact = bool(
        (groups_per_split == 1).all()
    )

    all_assignments.append(split_data)

    print(f"Molecular overlap: {molecular_overlap}")
    print(f"Scaffold overlap: {scaffold_overlap}")
    print(f"All groups intact: {groups_are_intact}")

    if molecular_overlap != 0 or scaffold_overlap != 0:
        raise AssertionError(
            f"Leakage detected for seed {seed}"
        )

    if not groups_are_intact:
        raise AssertionError(
            f"A group was divided for seed {seed}"
        )


# ============================================================
# 6. CHECK REPRODUCIBILITY
# ============================================================

first_run = create_scaffold_split(data, 42)
second_run = create_scaffold_split(data, 42)

reproducible = (
    first_run["group_key"].tolist()
    == second_run["group_key"].tolist()
    and first_run["split"].tolist()
    == second_run["split"].tolist()
)

print("\n" + "=" * 65)
print("REPRODUCIBILITY CHECK")
print("=" * 65)
print(f"Seed 42 reproducible: {reproducible}")

if not reproducible:
    raise AssertionError("Reproducibility check failed.")


# ============================================================
# 7. SAVE RESULTS
# ============================================================

all_assignments_df = pd.concat(
    all_assignments,
    ignore_index=True
)

summary_df = pd.DataFrame(summary_records)

final_manifest = first_run.copy()

all_assignments_df.to_csv(
    OUTPUT_DIR / "all_seed_assignments.csv",
    index=False
)

summary_df.to_csv(
    OUTPUT_DIR / "seed_robustness_summary.csv",
    index=False
)

final_manifest.to_csv(
    OUTPUT_DIR / "final_split_manifest.csv",
    index=False
)

print("\n" + "=" * 65)
print("EXPERIMENT OUTPUTS")
print("=" * 65)

print("Saved:")
print("1. all_seed_assignments.csv")
print("2. seed_robustness_summary.csv")
print("3. final_split_manifest.csv")

print("\nFinal split counts:")

print(
    final_manifest["split"].value_counts()
    .reindex(["train", "validation", "test"])
)

print("\nEXP-0007 execution completed.")
