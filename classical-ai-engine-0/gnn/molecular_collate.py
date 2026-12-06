
import torch


# ==========================================
# OTODUS MolLM-0
# EXP-0011: Molecular Graph Batching
# ==========================================

def molecular_collate(graphs):

    if not graphs:
        raise ValueError("Cannot batch an empty graph list.")

    node_features = []
    edge_indices = []
    edge_attributes = []
    batch_indices = []
    targets = []
    smiles_list = []

    node_offset = 0

    for graph_id, graph in enumerate(graphs):

        x = graph["node_features"]
        edge_index = graph["edge_index"]
        edge_attr = graph["edge_attributes"]
        target = graph["target"]

        # Validate graph dimensions
        if x.ndim != 2:
            raise ValueError("Node features must be 2D.")

        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError("Edge index must have shape [2, num_edges].")

        if edge_attr.ndim != 2:
            raise ValueError("Edge attributes must be 2D.")

        if edge_index.shape[1] != edge_attr.shape[0]:
            raise ValueError("Edge and edge attribute counts differ.")

        # Validate edge indices
        if edge_index.numel() > 0:
            if edge_index.min().item() < 0:
                raise ValueError("Negative edge index found.")

            if edge_index.max().item() >= x.shape[0]:
                raise ValueError("Edge index exceeds node count.")

        # Add node features
        node_features.append(x)

        # Offset edge indices to reference
        # nodes in the combined graph
        edge_indices.append(edge_index + node_offset)

        edge_attributes.append(edge_attr)

        # Record which graph each node belongs to
        batch_indices.append(
            torch.full(
                (x.shape[0],),
                graph_id,
                dtype=torch.long
            )
        )

        # One scalar target per molecule
        if target.numel() != 1:
            raise ValueError("Expected one target per molecule.")

        targets.append(target.reshape(1))

        smiles_list.append(graph.get("smiles", ""))

        node_offset += x.shape[0]

    # Combine all molecular graphs
    combined_nodes = torch.cat(node_features, dim=0)

    combined_edges = torch.cat(edge_indices, dim=1)

    combined_edge_attributes = torch.cat(
        edge_attributes, dim=0
    )

    combined_batch = torch.cat(batch_indices, dim=0)

    combined_targets = torch.stack(targets).reshape(-1, 1)

    return {
        "node_features": combined_nodes,
        "edge_index": combined_edges,
        "edge_attributes": combined_edge_attributes,
        "batch": combined_batch,
        "target": combined_targets,
        "smiles": smiles_list
    }


# ==========================================
# TEST
# ==========================================

if __name__ == "__main__":

    from torch.utils.data import DataLoader
    from molecular_dataset import MolecularDataset

    dataset = MolecularDataset(
        csv_path=r"C:\OTODUS-QUANTARA\datasets\raw\delaney-processed.csv"
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        collate_fn=molecular_collate
    )

    batch = next(iter(loader))

    print("\nOTODUS MolLM-0")
    print("EXP-0011: Molecular Graph Batching")
    print("=" * 50)

    print("Molecules:", len(batch["smiles"]))
    print("Node features:", batch["node_features"].shape)
    print("Edge index:", batch["edge_index"].shape)
    print("Edge attributes:", batch["edge_attributes"].shape)
    print("Batch assignment:", batch["batch"].shape)
    print("Targets:", batch["target"].shape)

    print("\nNodes per molecule:")
    print(torch.bincount(batch["batch"]))

    print("\nBatching successful!")
