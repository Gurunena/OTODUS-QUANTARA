
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
from rdkit import Chem

# ============================================================
# EXP-0008: FEATURE DATASET PREPARATION
# ============================================================

ROOT = Path(r"C:\OTODUS-QUANTARA")

DATASET_PATH = ROOT / "datasets" / "raw" / "delaney-processed.csv"

MANIFEST_PATH = (
    ROOT / "experiments"
    / "EXP-0007-scaffold-split-robustness"
    / "final_split_manifest.csv"
)

OUTPUT_DIR = (
    ROOT / "experiments"
    / "EXP-0008-classical-molecular-baselines"
    / "results"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Import existing project engines
sys.path.insert(
    0, str(ROOT / "classical-ai-engine-0" / "descriptors")
)
sys.path.insert(
    0, str(ROOT / "classical-ai-engine-0" / "fingerprints")
)

from molecular_descriptors import (
    DESCRIPTOR_NAMES,
    generate_descriptors
)

from molecular_fingerprints import generate_fingerprint


TARGET_COLUMN = "measured log solubility in mols per litre"

print("=" * 65)
print("OTODUS QUANTARA - EXP-0008")
print("MOLECULAR FEATURE DATASET PREPARATION")
print("=" * 65)

# ------------------------------------------------------------
# 1. Load original dataset and fixed split manifest
# ------------------------------------------------------------

dataset = pd.read_csv(DATASET_PATH).reset_index(drop=True)
manifest = pd.read_csv(MANIFEST_PATH)

required_manifest_columns = [
    "original_index",
    "compound_id",
    "smiles",
    "canonical_smiles",
    "target",
    "split",
    "seed"
]

missing_columns = [
    col for col in required_manifest_columns
    if col not in manifest.columns
]

if missing_columns:
    raise ValueError(
        f"Missing manifest columns: {missing_columns}"
    )

if TARGET_COLUMN not in dataset.columns:
    raise ValueError(f"Missing target column: {TARGET_COLUMN}")

if manifest["original_index"].duplicated().any():
    raise ValueError("Duplicate original_index values in manifest.")

if len(dataset) != len(manifest):
    raise ValueError(
        f"Record count mismatch: dataset={len(dataset)}, "
        f"manifest={len(manifest)}"
    )

# ------------------------------------------------------------
# 2. Verify dataset-to-manifest alignment
# ------------------------------------------------------------

if not manifest["original_index"].between(
    0, len(dataset) - 1
).all():
    raise ValueError("Manifest contains invalid original_index values.")

original_rows = dataset.iloc[
    manifest["original_index"].to_numpy()
].reset_index(drop=True)

if not np.allclose(
    original_rows[TARGET_COLUMN].to_numpy(dtype=float),
    manifest["target"].to_numpy(dtype=float),
    rtol=0,
    atol=1e-8
):
    raise ValueError("Target mismatch between dataset and manifest.")

if not (
    original_rows["smiles"].astype(str).to_numpy()
    == manifest["smiles"].astype(str).to_numpy()
).all():
    raise ValueError("SMILES mismatch between dataset and manifest.")

if manifest["seed"].nunique() != 1:
    raise ValueError("Manifest contains multiple split seeds.")

if manifest["seed"].iloc[0] != 42:
    raise ValueError("Expected the finalized seed-42 manifest.")

expected_counts = {
    "train": 902,
    "validation": 113,
    "test": 113
}

actual_counts = manifest["split"].value_counts().to_dict()

if actual_counts != expected_counts:
    raise ValueError(
        f"Unexpected split distribution: {actual_counts}"
    )

print("\nDATASET ALIGNMENT VERIFIED")
print("Original records:", len(dataset))
print("Manifest records:", len(manifest))
print("Target agreement: PASS")
print("SMILES agreement: PASS")
print("Split seed:", manifest["seed"].iloc[0])
print("Split distribution:", actual_counts)

# ------------------------------------------------------------
# 3. Generate molecular descriptors and fingerprints
# ------------------------------------------------------------

descriptor_rows = []
fingerprint_rows = []

for row_number, row in manifest.iterrows():

    smiles = row["smiles"]

    # Validate molecular structure
    molecule = Chem.MolFromSmiles(smiles)

    if molecule is None:
        raise ValueError(
            f"Invalid SMILES at manifest row {row_number}"
        )

    # Generate 32 descriptors
    descriptor_values = generate_descriptors(smiles)

    descriptor_vector = np.array(
        [descriptor_values[name] for name in DESCRIPTOR_NAMES],
        dtype=np.float64
    )

    # Generate 2048-bit Morgan fingerprint
    fingerprint, fingerprint_vector = generate_fingerprint(
        smiles
    )

    if descriptor_vector.shape != (32,):
        raise ValueError("Unexpected descriptor dimensions.")

    if fingerprint_vector.shape != (2048,):
        raise ValueError("Unexpected fingerprint dimensions.")

    if not np.isfinite(descriptor_vector).all():
        raise ValueError(
            f"Non-finite descriptor at row {row_number}"
        )

    if not np.isfinite(fingerprint_vector).all():
        raise ValueError(
            f"Non-finite fingerprint at row {row_number}"
        )

    descriptor_rows.append(descriptor_vector)
    fingerprint_rows.append(fingerprint_vector)

    if (row_number + 1) % 100 == 0:
        print(
            f"Processed {row_number + 1}/{len(manifest)} molecules"
        )

# ------------------------------------------------------------
# 4. Build feature matrices
# ------------------------------------------------------------

X_descriptors = np.vstack(descriptor_rows).astype(np.float64)

X_fingerprints = np.vstack(fingerprint_rows).astype(np.uint8)

X_combined = np.hstack(
    [X_descriptors, X_fingerprints]
)

y = manifest["target"].to_numpy(dtype=np.float64)

splits = manifest["split"].to_numpy(dtype=str)

# ------------------------------------------------------------
# 5. Final integrity checks
# ------------------------------------------------------------

assert X_descriptors.shape == (1128, 32)
assert X_fingerprints.shape == (1128, 2048)
assert X_combined.shape == (1128, 2080)
assert y.shape == (1128,)
assert len(splits) == 1128

assert np.isfinite(X_descriptors).all()
assert np.isfinite(X_combined).all()
assert np.isfinite(y).all()

# ------------------------------------------------------------
# 6. Save feature datasets and metadata
# ------------------------------------------------------------

np.savez_compressed(
    OUTPUT_DIR / "molecular_features.npz",
    X_descriptors=X_descriptors,
    X_fingerprints=X_fingerprints,
    X_combined=X_combined,
    y=y,
    splits=splits
)

metadata = manifest[
    [
        "original_index",
        "compound_id",
        "smiles",
        "canonical_smiles",
        "split",
        "seed"
    ]
].copy()

metadata.to_csv(
    OUTPUT_DIR / "feature_metadata.csv",
    index=False
)

feature_info = {
    "dataset": "Delaney ESOL",
    "records": len(manifest),
    "descriptor_count": X_descriptors.shape[1],
    "fingerprint_count": X_fingerprints.shape[1],
    "combined_feature_count": X_combined.shape[1],
    "fingerprint_type": "Morgan",
    "fingerprint_radius": 2,
    "fingerprint_size": 2048,
    "target": TARGET_COLUMN,
    "split_seed": 42,
    "split_counts": actual_counts,
    "descriptor_names": DESCRIPTOR_NAMES
}

with open(
    OUTPUT_DIR / "feature_information.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(feature_info, file, indent=4)

# ------------------------------------------------------------
# 7. Report
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("FEATURE GENERATION COMPLETED")
print("=" * 65)

print("Descriptor matrix:", X_descriptors.shape)
print("Fingerprint matrix:", X_fingerprints.shape)
print("Combined matrix:", X_combined.shape)
print("Target vector:", y.shape)

print("\nSplit distribution:")
print(pd.Series(splits).value_counts())

print("\nDescriptor matrix finite:", np.isfinite(X_descriptors).all())
print("Fingerprint matrix finite:", np.isfinite(X_fingerprints).all())

print("\nSaved outputs:")
print("1. results/molecular_features.npz")
print("2. results/feature_metadata.csv")
print("3. results/feature_information.json")

print("\nEXP-0008 FEATURE PREPARATION FINISHED")
