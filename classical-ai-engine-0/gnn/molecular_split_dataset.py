
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, Subset
from molecular_graph import build_molecular_graph


# ==========================================
# OTODUS MolLM-0
# EXP-0012: Split-Aware Molecular Dataset
# ==========================================

RAW_CSV = (
    r"C:\OTODUS-QUANTARA\datasets\raw"
    r"\delaney-processed.csv"
)

SPLIT_MANIFEST = (
    r"C:\OTODUS-QUANTARA\experiments"
    r"\EXP-0007-scaffold-split-robustness"
    r"\final_split_manifest.csv"
)

TARGET_COLUMN = "measured log solubility in mols per litre"

EXPECTED_SPLITS = {
    "train": 902,
    "validation": 113,
    "test": 113
}


class MolecularSplitDataset(Dataset):

    def __init__(
        self,
        raw_csv=RAW_CSV,
        manifest_csv=SPLIT_MANIFEST
    ):

        print("Loading raw molecular dataset...")

        raw = pd.read_csv(raw_csv)

        print("Loading frozen split manifest...")

        manifest = pd.read_csv(manifest_csv)

        # ----------------------------------
        # 1. Required column validation
        # ----------------------------------

        required_raw = ["smiles", TARGET_COLUMN]

        required_manifest = [
            "original_index",
            "smiles",
            "target",
            "split",
            "seed"
        ]

        for column in required_raw:
            if column not in raw.columns:
                raise ValueError(
                    f"Missing raw dataset column: {column}"
                )

        for column in required_manifest:
            if column not in manifest.columns:
                raise ValueError(
                    f"Missing manifest column: {column}"
                )

        # ----------------------------------
        # 2. Validate dataset dimensions
        # ----------------------------------

        if len(raw) != 1128:
            raise ValueError(
                f"Expected 1128 raw rows, found {len(raw)}"
            )

        if len(manifest) != 1128:
            raise ValueError(
                f"Expected 1128 manifest rows, found {len(manifest)}"
            )

        # ----------------------------------
        # 3. Validate original indices
        # ----------------------------------

        if manifest["original_index"].isna().any():
            raise ValueError("Missing original indices.")

        if manifest["original_index"].duplicated().any():
            raise ValueError("Duplicate original indices.")

        manifest_indices = set(
            manifest["original_index"].astype(int)
        )

        expected_indices = set(range(len(raw)))

        if manifest_indices != expected_indices:
            raise ValueError(
                "Manifest indices do not match raw CSV row positions."
            )

        # ----------------------------------
        # 4. Validate frozen seed
        # ----------------------------------

        seeds = manifest["seed"].unique()

        if len(seeds) != 1 or int(seeds[0]) != 42:
            raise ValueError(
                f"Unexpected experiment seed: {seeds}"
            )

        # ----------------------------------
        # 5. Validate split distribution
        # ----------------------------------

        split_counts = manifest["split"].value_counts().to_dict()

        if split_counts != EXPECTED_SPLITS:
            raise ValueError(
                f"Unexpected split distribution: {split_counts}"
            )

        # ----------------------------------
        # 6. Reconstruct original CSV index
        # ----------------------------------

        raw = raw.reset_index()

        raw = raw.rename(
            columns={"index": "original_index"}
        )

        # ----------------------------------
        # 7. Join manifest with raw dataset
        # ----------------------------------

        merged = manifest.merge(
            raw,
            on="original_index",
            how="left",
            suffixes=("_manifest", "_raw"),
            validate="one_to_one",
            indicator=True
        )

        if not (merged["_merge"] == "both").all():
            raise ValueError(
                "Some manifest records could not be matched."
            )

        # ----------------------------------
        # 8. Verify SMILES consistency
        # ----------------------------------

        smiles_match = (
            merged["smiles_manifest"]
            == merged["smiles_raw"]
        )

        if not smiles_match.all():
            raise ValueError(
                "SMILES mismatch between manifest and raw CSV."
            )

        # ----------------------------------
        # 9. Verify target consistency
        # ----------------------------------

        raw_targets = merged[TARGET_COLUMN].to_numpy(
            dtype=np.float64
        )

        manifest_targets = merged["target"].to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(raw_targets).all():
            raise ValueError("Invalid raw target values.")

        if not np.isfinite(manifest_targets).all():
            raise ValueError("Invalid manifest target values.")

        if not np.allclose(
            raw_targets,
            manifest_targets,
            rtol=1e-6,
            atol=1e-6
        ):
            raise ValueError(
                "Target mismatch between manifest and raw CSV."
            )

        # ----------------------------------
        # 10. Build molecular graphs
        # ----------------------------------

        self.graphs = []
        self.split_indices = {
            "train": [],
            "validation": [],
            "test": []
        }

        print("Building molecular graphs...")

        for row in merged.itertuples(index=False):

            smiles = row.smiles_raw
            target = getattr(row, TARGET_COLUMN.replace(" ", "_"), None)

            # Access the original target by column name
            # using the merged dataframe position below.

        for _, row in merged.iterrows():

            smiles = row["smiles_raw"]
            target = float(row[TARGET_COLUMN])

            split = row["split"]
            original_index = int(row["original_index"])

            graph = build_molecular_graph(smiles)

            if graph is None:
                raise ValueError(
                    f"Graph construction failed at index "
                    f"{original_index}: {smiles}"
                )

            self.graphs.append({
                "smiles": smiles,

                "node_features": torch.tensor(
                    graph["node_features"],
                    dtype=torch.float32
                ),

                "edge_index": torch.tensor(
                    graph["edge_index"],
                    dtype=torch.long
                ),

                "edge_attributes": torch.tensor(
                    graph["edge_attributes"],
                    dtype=torch.float32
                ),

                "target": torch.tensor(
                    [target],
                    dtype=torch.float32
                ),

                "original_index": original_index,
                "split": split
            })

            self.split_indices[split].append(
                original_index
            )

        # ----------------------------------
        # 11. Final integrity checks
        # ----------------------------------

        if len(self.graphs) != 1128:
            raise ValueError(
                "Not all molecular graphs were created."
            )

        print("All molecular graphs created successfully.")

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, index):
        return self.graphs[index]

    def get_split(self, split):

        if split not in self.split_indices:
            raise ValueError(
                f"Unknown split: {split}"
            )

        # Convert original CSV indices into dataset positions.
        index_to_position = {
            graph["original_index"]: position
            for position, graph in enumerate(self.graphs)
        }

        positions = [
            index_to_position[index]
            for index in self.split_indices[split]
        ]

        return Subset(self, positions)


# ==========================================
# TEST
# ==========================================

if __name__ == "__main__":

    dataset = MolecularSplitDataset()

    train_dataset = dataset.get_split("train")
    validation_dataset = dataset.get_split("validation")
    test_dataset = dataset.get_split("test")

    print("\nOTODUS MolLM-0")
    print("EXP-0012: Split-Aware Dataset")
    print("=" * 50)

    print("Total molecules:", len(dataset))
    print("Training molecules:", len(train_dataset))
    print("Validation molecules:", len(validation_dataset))
    print("Test molecules:", len(test_dataset))

    print("\nSplit integrity:")

    print(
        "Training:",
        len(train_dataset) == 902
    )

    print(
        "Validation:",
        len(validation_dataset) == 113
    )

    print(
        "Test:",
        len(test_dataset) == 113
    )

    print("\nExample training molecule:")
    print("SMILES:", train_dataset[0]["smiles"])
    print("Target:", train_dataset[0]["target"])
    print("Original index:", train_dataset[0]["original_index"])

    print("\nEXP-0012 dataset loading completed!")
