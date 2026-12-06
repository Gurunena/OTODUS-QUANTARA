
import torch
import pandas as pd

from torch.utils.data import Dataset
from molecular_graph import build_molecular_graph


class MolecularDataset(Dataset):

    def __init__(
        self,
        csv_path,
        smiles_column="smiles",
        target_column="measured log solubility in mols per litre"
    ):

        self.data = pd.read_csv(csv_path)

        self.smiles_column = smiles_column
        self.target_column = target_column

        self.graphs = []

        for _, row in self.data.iterrows():

            smiles = row[smiles_column]
            target = row[target_column]

            graph = build_molecular_graph(smiles)

            if graph is None:
                raise ValueError(
                    f"Invalid molecular graph: {smiles}"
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
                )
            })

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, index):
        return self.graphs[index]


if __name__ == "__main__":

    dataset = MolecularDataset(
        csv_path="datasets/raw/delaney-processed.csv"
    )

    print("\nOTODUS MolLM-0")
    print("Molecular Dataset Loader")
    print("=" * 50)

    print("Total molecules:", len(dataset))

    sample = dataset[0]

    print("SMILES:", sample["smiles"])
    print("Node shape:", sample["node_features"].shape)
    print("Edge shape:", sample["edge_index"].shape)
    print("Target:", sample["target"])

    print("\nDataset loading successful!")
