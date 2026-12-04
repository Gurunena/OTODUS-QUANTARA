
from pathlib import Path
import pandas as pd
from rdkit import Chem

# ==========================================
# EXP-0005: Duplicate Label Conflict Analysis
# ==========================================

TARGET_COLUMN = "measured log solubility in mols per litre"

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
        "Could not find delaney-processed.csv."
    )

OUTPUT_DIR = Path(
    "experiments/EXP-0005-duplicate-label-analysis"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATASET_PATH)

required_columns = [
    "Compound ID",
    "smiles",
    TARGET_COLUMN
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")


# ==========================================
# Generate canonical molecular representations
# ==========================================

def canonicalize_smiles(smiles):

    mol = Chem.MolFromSmiles(str(smiles))

    if mol is None:
        return None

    return Chem.MolToSmiles(
        mol,
        canonical=True,
        isomericSmiles=True
    )


df["canonical_smiles"] = df["smiles"].apply(
    canonicalize_smiles
)

df[TARGET_COLUMN] = pd.to_numeric(
    df[TARGET_COLUMN],
    errors="coerce"
)

# Preserve the original dataset.
# All analysis happens on a separate DataFrame.
valid_df = df.dropna(
    subset=["canonical_smiles", TARGET_COLUMN]
).copy()


# ==========================================
# Identify duplicate representation groups
# ==========================================

duplicate_df = valid_df[
    valid_df.duplicated(
        subset=["canonical_smiles"],
        keep=False
    )
].copy()


# ==========================================
# Analyze target differences
# ==========================================

results = []

for canonical, group in duplicate_df.groupby(
    "canonical_smiles"
):

    values = group[TARGET_COLUMN].tolist()

    minimum = min(values)
    maximum = max(values)

    difference = maximum - minimum

    # ESOL measured target is log10 solubility.
    # This ratio compares the highest and lowest values.
    ratio = 10 ** difference

    exact_match = difference == 0

    results.append({

        "canonical_smiles": canonical,

        "compound_ids": " | ".join(
            group["Compound ID"].astype(str)
        ),

        "number_of_records": len(group),

        "measured_values": " | ".join(
            str(value) for value in values
        ),

        "minimum_log_solubility": minimum,

        "maximum_log_solubility": maximum,

        "mean_log_solubility": sum(values) / len(values),

        "label_difference": difference,

        "approximate_solubility_ratio": ratio,

        "labels_exactly_match": exact_match,

        "label_status": (
            "EXACT_MATCH"
            if exact_match
            else "CONFLICTING_LABELS"
        )
    })


results_df = pd.DataFrame(results)

if not results_df.empty:
    results_df = results_df.sort_values(
        "label_difference",
        ascending=False
    )


# ==========================================
# Save detailed reports
# ==========================================

duplicate_df.to_csv(
    OUTPUT_DIR / "duplicate_records.csv",
    index=False
)

results_df.to_csv(
    OUTPUT_DIR / "duplicate_label_summary.csv",
    index=False
)


# ==========================================
# Print experiment results
# ==========================================

print("\n" + "=" * 60)
print("OTODUS QUANTARA - EXP-0005")
print("DUPLICATE LABEL CONFLICT ANALYSIS")
print("=" * 60)

print(f"\nDataset: {DATASET_PATH}")

print("Total dataset records:", len(df))

print("Duplicate records:", len(duplicate_df))

print("Duplicate representation groups:", len(results_df))

if not results_df.empty:

    exact_count = int(
        results_df["labels_exactly_match"].sum()
    )

    conflict_count = len(results_df) - exact_count

    print("\nLABEL SUMMARY")

    print("Groups with exactly matching labels:", exact_count)

    print("Groups with conflicting labels:", conflict_count)

    print("\nDUPLICATE GROUP RESULTS")

    for _, row in results_df.iterrows():

        print("\n" + "-" * 50)

        print("Compounds:", row["compound_ids"])

        print("Measurements:", row["measured_values"])

        print(
            "Label difference:",
            round(row["label_difference"], 6)
        )

        print(
            "Approximate solubility ratio:",
            round(row["approximate_solubility_ratio"], 4)
        )

        print("Status:", row["label_status"])

else:
    print("\nNo duplicate groups found.")


# ==========================================
# Final report
# ==========================================

print("\nSAVED OUTPUTS")

print(OUTPUT_DIR / "duplicate_records.csv")

print(OUTPUT_DIR / "duplicate_label_summary.csv")

print("\nOriginal dataset was not modified.")

print("\nEXP-0005 completed!")
