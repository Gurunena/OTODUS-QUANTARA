
from pathlib import Path
import pandas as pd
from rdkit import Chem

# ==========================================
# EXP-0004: Stereochemistry and Duplicate Identity Audit
# ==========================================

# Locate the dataset without assuming singular/plural folder naming.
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
        "Could not find delaney-processed.csv. "
        "Check datasets/raw or datasets/raw."
    )

OUTPUT_DIR = Path("experiments/EXP-0004-stereochemistry-audit")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATASET_PATH)

required_columns = ["Compound ID", "smiles"]
for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")


def analyze_smiles(smiles):
    """Extract structural and stereochemical information."""

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    isomeric = Chem.MolToSmiles(
        mol,
        canonical=True,
        isomericSmiles=True
    )

    non_isomeric = Chem.MolToSmiles(
        mol,
        canonical=True,
        isomericSmiles=False
    )

    chiral_centers = Chem.FindMolChiralCenters(
        mol,
        includeUnassigned=True,
        includeCIP=True
    )

    return {
        "canonical_isomeric": isomeric,
        "canonical_non_isomeric": non_isomeric,
        "chiral_center_count": len(chiral_centers),
        "chiral_centers": str(chiral_centers),
        "has_stereo_marker": any(
            marker in smiles for marker in ["@", "/", "\\"]
        ),
        "has_assigned_chirality": any(
            label != "?" for _, label in chiral_centers
        ),
        "inchi_key": Chem.MolToInchiKey(mol)
    }


# ==========================================
# Analyze every molecule
# ==========================================

records = []

for _, row in df.iterrows():

    result = analyze_smiles(str(row["smiles"]))

    if result is None:
        continue

    records.append({
        "compound_id": row["Compound ID"],
        "original_smiles": row["smiles"],
        **result
    })

audit_df = pd.DataFrame(records)

# Save the full molecule-level audit.
audit_df.to_csv(
    OUTPUT_DIR / "molecule_stereochemistry_audit.csv",
    index=False
)


# ==========================================
# Identify duplicate groups
# using the same isomeric representation
# ==========================================

duplicate_groups = audit_df[
    audit_df.duplicated(
        subset=["canonical_isomeric"],
        keep=False
    )
].copy()

duplicate_groups = duplicate_groups.sort_values(
    "canonical_isomeric"
)

duplicate_groups.to_csv(
    OUTPUT_DIR / "duplicate_stereochemistry_details.csv",
    index=False
)


# ==========================================
# Summarize each duplicate group
# ==========================================

summaries = []

for canonical, group in duplicate_groups.groupby(
    "canonical_isomeric"
):

    summaries.append({
        "canonical_isomeric": canonical,
        "compound_ids": " | ".join(
            group["compound_id"].astype(str)
        ),
        "number_of_records": len(group),
        "number_of_distinct_nonisomeric_smiles": (
            group["canonical_non_isomeric"].nunique()
        ),
        "stereo_markers_present": (
            group["has_stereo_marker"].any()
        ),
        "maximum_chiral_centres": (
            group["chiral_center_count"].max()
        ),
        "inchi_keys": " | ".join(
            group["inchi_key"].astype(str)
        )
    })

summary_df = pd.DataFrame(summaries)

summary_df.to_csv(
    OUTPUT_DIR / "duplicate_group_summary.csv",
    index=False
)


# ==========================================
# Print results
# ==========================================

print("\n" + "=" * 60)
print("OTODUS QUANTARA - EXP-0004")
print("STEREOCHEMISTRY AUDIT")
print("=" * 60)

print(f"\nDataset: {DATASET_PATH}")
print(f"Total molecules analyzed: {len(audit_df)}")

print(
    "\nMolecules with explicit stereochemical markers:",
    int(audit_df["has_stereo_marker"].sum())
)

print(
    "Molecules with assigned chiral centres:",
    int(audit_df["has_assigned_chirality"].sum())
)

print(
    "Molecules with detected chiral centres:",
    int((audit_df["chiral_center_count"] > 0).sum())
)

print(
    "\nDuplicate records:",
    len(duplicate_groups)
)

print(
    "Duplicate structural groups:",
    len(summary_df)
)

print("\nDUPLICATE GROUP DETAILS")

if summary_df.empty:
    print("No duplicate groups found.")
else:
    for _, row in summary_df.iterrows():

        print("\n-----------------------------------")
        print("Compounds:", row["compound_ids"])
        print("Records:", row["number_of_records"])
        print(
            "Distinct non-isomeric structures:",
            row["number_of_distinct_nonisomeric_smiles"]
        )
        print(
            "Explicit stereo markers:",
            row["stereo_markers_present"]
        )
        print(
            "Maximum chiral centres:",
            row["maximum_chiral_centres"]
        )
        print("InChIKeys:", row["inchi_keys"])

print("\nSaved experiment outputs:")
print(OUTPUT_DIR / "molecule_stereochemistry_audit.csv")
print(OUTPUT_DIR / "duplicate_stereochemistry_details.csv")
print(OUTPUT_DIR / "duplicate_group_summary.csv")

print("\nEXP-0004 audit completed!")
