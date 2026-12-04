
import torch
import torch.nn as nn
import torch.nn.functional as F

from molecular_graph import build_molecular_graph


# ==========================================
# OTODUS MolLM-0
# Molecular Graph Neural Network
# ==========================================

class MolecularGNN(nn.Module):

    def __init__(
        self,
        node_dim=9,
        edge_dim=6,
        hidden_dim=64,
        num_layers=2
    ):
        super().__init__()

        self.hidden_dim = hidden_dim

        # 1. Convert atom features into embeddings
        self.node_encoder = nn.Linear(
            node_dim,
            hidden_dim
        )

        # 2. Generate messages between atoms
        self.message_network = nn.Sequential(
            nn.Linear(
                hidden_dim * 2 + edge_dim,
                hidden_dim
            ),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 3. Update atom representations
        self.update_network = nn.Sequential(
            nn.Linear(
                hidden_dim * 2,
                hidden_dim
            ),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.num_layers = num_layers

    def forward(
        self,
        node_features,
        edge_index,
        edge_attributes
    ):

        # Initial atom representations
        h = self.node_encoder(node_features)

        source = edge_index[0]
        destination = edge_index[1]

        # Message passing
        for layer in range(self.num_layers):

            # Gather source and destination embeddings
            source_features = h[source]
            destination_features = h[destination]

            # Construct edge messages
            message_input = torch.cat(
                [
                    source_features,
                    destination_features,
                    edge_attributes
                ],
                dim=1
            )

            messages = self.message_network(
                message_input
            )

            # Aggregate messages at destination nodes
            aggregated = torch.zeros_like(h)

            aggregated.index_add_(
                0,
                destination,
                messages
            )

            # Update node representations
            update_input = torch.cat(
                [h, aggregated],
                dim=1
            )

            h = self.update_network(update_input)

        # Mean pooling: atoms -> molecule
        graph_embedding = torch.mean(
            h,
            dim=0
        )

        return graph_embedding, h


# ==========================================
# Testing
# ==========================================

if __name__ == "__main__":

    torch.manual_seed(42)

    smiles = "CCO"

    graph = build_molecular_graph(smiles)

    # Convert NumPy arrays to PyTorch tensors
    node_features = torch.tensor(
        graph["node_features"],
        dtype=torch.float32
    )

    edge_index = torch.tensor(
        graph["edge_index"],
        dtype=torch.long
    )

    edge_attributes = torch.tensor(
        graph["edge_attributes"],
        dtype=torch.float32
    )

    # Initialize GNN
    model = MolecularGNN(
        node_dim=9,
        edge_dim=6,
        hidden_dim=64,
        num_layers=2
    )

    # Generate molecular representations
    graph_embedding, node_embeddings = model(
        node_features,
        edge_index,
        edge_attributes
    )

    print("\nOTODUS MolLM-0")
    print("Molecular Graph Neural Network")
    print("=" * 50)

    print("\nInput node shape:",
          node_features.shape)

    print("Input edge shape:",
          edge_index.shape)

    print("Node embeddings shape:",
          node_embeddings.shape)

    print("Molecular embedding shape:",
          graph_embedding.shape)

    print("\nMolecular embedding:")
    print(graph_embedding.detach().numpy())

    print("\nGNN execution successful!")
