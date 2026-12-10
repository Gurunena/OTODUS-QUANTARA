
import torch

from torch.utils.data import DataLoader

from molecular_split_dataset import MolecularSplitDataset
from molecular_collate import molecular_collate
from molecular_gnn import MolecularGNN


# ==========================================
# OTODUS MolLM-0
# EXP-0013: PyTorch DataLoader Integration
# ==========================================

BATCH_SIZE = 16

def main():

    torch.manual_seed(42)

    # --------------------------------------
    # 1. Load verified molecular dataset
    # --------------------------------------

    dataset = MolecularSplitDataset()

    train_dataset = dataset.get_split("train")
    validation_dataset = dataset.get_split("validation")
    test_dataset = dataset.get_split("test")

    # --------------------------------------
    # 2. Create PyTorch DataLoaders
    # --------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=molecular_collate,
        num_workers=0
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=molecular_collate,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=molecular_collate,
        num_workers=0
    )

    # --------------------------------------
    # 3. Initialize GNN
    # --------------------------------------

    model = MolecularGNN(
        node_dim=9,
        edge_dim=6,
        hidden_dim=64,
        num_layers=2
    )

    criterion = torch.nn.MSELoss()

    # --------------------------------------
    # 4. Retrieve one training batch
    # --------------------------------------

    batch = next(iter(train_loader))

    predictions, embeddings, node_embeddings = model(
        batch["node_features"],
        batch["edge_index"],
        batch["edge_attributes"],
        batch["batch"]
    )

    loss = criterion(
        predictions,
        batch["target"]
    )

    # --------------------------------------
    # 5. Validate forward and backward
    # --------------------------------------

    model.zero_grad()

    loss.backward()

    gradients_valid = all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all().item()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    # --------------------------------------
    # 6. Report
    # --------------------------------------

    print("\nOTODUS MolLM-0")
    print("EXP-0013: DataLoader Integration")
    print("=" * 50)

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(validation_loader))
    print("Test batches:", len(test_loader))

    print("\nFirst training batch:")
    print("Molecules:", len(batch["smiles"]))
    print("Node features:", batch["node_features"].shape)
    print("Edge index:", batch["edge_index"].shape)
    print("Edge attributes:", batch["edge_attributes"].shape)
    print("Batch assignment:", batch["batch"].shape)
    print("Targets:", batch["target"].shape)

    print("\nGNN output:")
    print("Predictions:", predictions.shape)
    print("Graph embeddings:", embeddings.shape)
    print("Node embeddings:", node_embeddings.shape)

    print("\nDummy-batch MSE loss:", loss.item())
    print("All parameter gradients valid:", gradients_valid)

    print("\nEXP-0013 pipeline test completed!")


if __name__ == "__main__":
    main()
