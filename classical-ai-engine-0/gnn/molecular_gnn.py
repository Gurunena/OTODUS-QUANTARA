
import torch
import torch.nn as nn
import torch.nn.functional as F

from molecular_graph import build_molecular_graph


# ==========================================
# OTODUS QUANTARA
# EXP-0011
# Molecular Graph Neural Network
# ==========================================

class MolecularGNN(nn.Module):

    def __init__(
        self,
        node_dim=9,
        edge_dim=6,
        hidden_dim=64,
        num_layers=2,
        dropout=0.1
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # 1. Initial node encoder
        self.node_encoder = nn.Linear(
            node_dim,
            hidden_dim
        )

        # 2. Independent message networks
        self.message_networks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(
                    hidden_dim * 2 + edge_dim,
                    hidden_dim
                ),
                nn.ReLU(),
                nn.Linear(
                    hidden_dim,
                    hidden_dim
                ),
                nn.ReLU()
            )
            for _ in range(num_layers)
        ])

        # 3. Independent node update networks
        self.update_networks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(
                    hidden_dim * 2,
                    hidden_dim
                ),
                nn.ReLU(),
                nn.Linear(
                    hidden_dim,
                    hidden_dim
                )
            )
            for _ in range(num_layers)
        ])

        # 4. Layer normalization
        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim)
            for _ in range(num_layers)
        ])

        # 5. Molecular property regression head
        self.regression_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(
        self,
        node_features,
        edge_index,
        edge_attributes,
        batch=None
    ):

        # Initial atom representations
        h = self.node_encoder(node_features)

        source = edge_index[0]
        destination = edge_index[1]

        # Message passing
        for layer in range(self.num_layers):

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

            messages = self.message_networks[layer](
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

            update = self.update_networks[layer](
                update_input
            )

            # Residual connection + normalization
            h = self.norms[layer](h + update)

        # Global mean pooling
        if batch is None:

            graph_embedding = h.mean(
                dim=0,
                keepdim=True
            )

        else:

            num_graphs = int(batch.max().item()) + 1

            graph_embedding = torch.zeros(
                num_graphs,
                self.hidden_dim,
                dtype=h.dtype,
                device=h.device
            )

            graph_embedding.index_add_(
                0,
                batch,
                h
            )

            counts = torch.bincount(
                batch,
                minlength=num_graphs
            ).to(h.dtype).unsqueeze(1)

            graph_embedding = (
                graph_embedding /
                counts.clamp_min(1)
            )

        # Molecular property prediction
        prediction = self.regression_head(
            graph_embedding
        )

        return prediction, graph_embedding, h


# ==========================================
# EXP-0011 TEST
# ==========================================

if __name__ == "__main__":

    torch.manual_seed(42)

    smiles = "CCO"

    graph = build_molecular_graph(smiles)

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

    model = MolecularGNN(
        node_dim=9,
        edge_dim=6,
        hidden_dim=64,
        num_layers=2
    )

    # Forward pass
    prediction, graph_embedding, node_embeddings = model(
        node_features,
        edge_index,
        edge_attributes
    )

    # Gradient verification
    target = torch.tensor([[0.5]])

    loss = F.mse_loss(
        prediction,
        target
    )

    model.zero_grad()
    loss.backward()

    gradient_exists = (
        model.node_encoder.weight.grad is not None
        and torch.isfinite(
            model.node_encoder.weight.grad
        ).all().item()
    )

    print("\nOTODUS MolLM-0")
    print("EXP-0011: Molecular GNN")
    print("=" * 50)

    print("Node features:", node_features.shape)
    print("Edge index:", edge_index.shape)
    print("Edge attributes:", edge_attributes.shape)

    print("Node embeddings:", node_embeddings.shape)
    print("Graph embedding:", graph_embedding.shape)
    print("Solubility prediction:", prediction.shape)

    print("Training loss:", loss.item())
    print("Gradient verification:", gradient_exists)

    print("\nGNN forward and backward tests completed!")
