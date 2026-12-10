from pathlib import Path
import copy
import json
import sys

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from torch.utils.data import DataLoader


# ============================================================
# EXP-0014: MOLECULAR GNN TRAINING BASELINE
# Solubility prediction on the frozen scaffold split
# ============================================================

# scripts/ -> EXP-0014-gnn-training/ -> experiments/ -> project root
ROOT = Path(__file__).resolve().parents[3]

GNN_DIR = ROOT / "classical-ai-engine-0" / "gnn"

EXPERIMENT_DIR = ROOT / "experiments" / "EXP-0014-gnn-training"

RESULTS_DIR = EXPERIMENT_DIR / "results"
MODELS_DIR = EXPERIMENT_DIR / "models"

# Reference baselines from the preceding classical experiment.
REFERENCE_SUMMARY = (
    ROOT / "experiments"
    / "EXP-0009-classical-molecular-baselines"
    / "results" / "best_model_summary.csv"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Import the project GNN engine modules.
sys.path.insert(0, str(GNN_DIR))

from molecular_split_dataset import MolecularSplitDataset
from molecular_collate import molecular_collate
from molecular_gnn import MolecularGNN


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

SEED = 42

BATCH_SIZE = 16
EPOCHS = 150
LEARNING_RATE = 1e-3

NODE_DIM = 9
EDGE_DIM = 6
HIDDEN_DIM = 64
NUM_LAYERS = 2
DROPOUT = 0.1

DEVICE = torch.device("cpu")


def calculate_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred)
    }


def evaluate(model, loader, target_mean, target_std):
    """Validation pass. Returns metrics in original log-solubility units."""

    model.eval()

    predictions = []
    targets = []

    with torch.no_grad():

        for batch in loader:

            output, _, _ = model(
                batch["node_features"].to(DEVICE),
                batch["edge_index"].to(DEVICE),
                batch["edge_attributes"].to(DEVICE),
                batch["batch"].to(DEVICE)
            )

            # Invert the training-set standardisation.
            output = output * target_std + target_mean

            predictions.append(output.cpu().numpy().reshape(-1))
            targets.append(batch["target"].numpy().reshape(-1))

    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)

    return calculate_metrics(targets, predictions), predictions, targets


def main():

    print("=" * 65)
    print("OTODUS QUANTARA - EXP-0014")
    print("MOLECULAR GNN TRAINING BASELINE")
    print("=" * 65)

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # --------------------------------------------------------
    # 1. Load the split-aware dataset
    # --------------------------------------------------------

    # The constructor runs the 11 EXP-0012 integrity gates.
    dataset = MolecularSplitDataset()

    train_dataset = dataset.get_split("train")
    validation_dataset = dataset.get_split("validation")

    # The test split is deliberately never requested.

    assert len(train_dataset) == 902
    assert len(validation_dataset) == 113

    print("\nSPLIT LOADED")
    print("Training molecules:", len(train_dataset))
    print("Validation molecules:", len(validation_dataset))
    print("Test molecules: NOT LOADED (reserved)")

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

    # --------------------------------------------------------
    # 2. Target standardisation from TRAINING data only
    # --------------------------------------------------------

    train_targets = np.array(
        [
            float(train_dataset[i]["target"].item())
            for i in range(len(train_dataset))
        ],
        dtype=np.float64
    )

    target_mean = float(train_targets.mean())
    target_std = float(train_targets.std(ddof=0))

    assert target_std > 0

    print("\nTARGET STANDARDISATION (train only)")
    print("Train target mean:", round(target_mean, 6))
    print("Train target std :", round(target_std, 6))

    target_mean_tensor = torch.tensor(
        target_mean,
        dtype=torch.float32,
        device=DEVICE
    )

    target_std_tensor = torch.tensor(
        target_std,
        dtype=torch.float32,
        device=DEVICE
    )

    # --------------------------------------------------------
    # 3. Model, optimiser, loss
    # --------------------------------------------------------

    model = MolecularGNN(
        node_dim=NODE_DIM,
        edge_dim=EDGE_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    ).to(DEVICE)

    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = torch.nn.MSELoss()

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("\nMODEL")
    print("Trainable parameters:", parameter_count)

    # --------------------------------------------------------
    # 4. Training loop
    # --------------------------------------------------------

    history = []

    best_mae = float("inf")
    best_epoch = None
    best_metrics = None
    best_state = None

    print("\nTRAINING")
    print("-" * 65)

    for epoch in range(1, EPOCHS + 1):

        model.train()

        epoch_loss = 0.0
        molecules_seen = 0

        for batch in train_loader:

            optimiser.zero_grad()

            predictions, _, _ = model(
                batch["node_features"].to(DEVICE),
                batch["edge_index"].to(DEVICE),
                batch["edge_attributes"].to(DEVICE),
                batch["batch"].to(DEVICE)
            )

            # Train in standardised target space.
            scaled_targets = (
                batch["target"].to(DEVICE) - target_mean_tensor
            ) / target_std_tensor

            loss = criterion(predictions, scaled_targets)

            loss.backward()
            optimiser.step()

            batch_size = scaled_targets.shape[0]

            epoch_loss += loss.item() * batch_size
            molecules_seen += batch_size

        train_loss = epoch_loss / molecules_seen

        validation_metrics, _, _ = evaluate(
            model,
            validation_loader,
            target_mean_tensor,
            target_std_tensor
        )

        history.append({
            "epoch": epoch,
            "train_loss_scaled": train_loss,
            "validation_MAE": validation_metrics["MAE"],
            "validation_RMSE": validation_metrics["RMSE"],
            "validation_R2": validation_metrics["R2"]
        })

        # Model selection on validation MAE, matching EXP-0009/0010.
        if validation_metrics["MAE"] < best_mae:

            best_mae = validation_metrics["MAE"]
            best_epoch = epoch
            best_metrics = dict(validation_metrics)
            best_state = copy.deepcopy(model.state_dict())

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:3d}  "
                f"train MSE (scaled): {train_loss:.4f}  "
                f"val MAE: {validation_metrics['MAE']:.4f}  "
                f"val RMSE: {validation_metrics['RMSE']:.4f}  "
                f"val R2: {validation_metrics['R2']:.4f}"
            )

    print("-" * 65)
    print("Best epoch:", best_epoch)
    print("Best validation MAE:", round(best_metrics["MAE"], 4))
    print("Best-epoch RMSE:", round(best_metrics["RMSE"], 4))
    print("Best-epoch R2:", round(best_metrics["R2"], 4))

    # --------------------------------------------------------
    # 5. Save history and checkpoint
    # --------------------------------------------------------

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        RESULTS_DIR / "training_history.csv",
        index=False
    )

    torch.save(
        {
            "experiment": "EXP-0014",
            "model_state_dict": best_state,
            "epoch": best_epoch,
            "validation_MAE": best_metrics["MAE"],
            "validation_RMSE": best_metrics["RMSE"],
            "validation_R2": best_metrics["R2"],
            "target_mean": target_mean,
            "target_std": target_std,
            "architecture": {
                "node_dim": NODE_DIM,
                "edge_dim": EDGE_DIM,
                "hidden_dim": HIDDEN_DIM,
                "num_layers": NUM_LAYERS,
                "dropout": DROPOUT
            }
        },
        MODELS_DIR / "best_model.pt"
    )

    # --------------------------------------------------------
    # 6. Comparison table against the classical baselines
    # --------------------------------------------------------

    reference = pd.read_csv(REFERENCE_SUMMARY)

    comparison_rows = [{
        "model": "Molecular GNN",
        "representation": "Molecular graph",
        "selection": f"epoch {best_epoch} of {EPOCHS}",
        "MAE": best_metrics["MAE"],
        "RMSE": best_metrics["RMSE"],
        "R2": best_metrics["R2"],
        "source": "EXP-0014 results/training_history.csv"
    }]

    representations = {
        "Mean Baseline": "None",
        "Descriptor Ridge": "Descriptors",
        "Fingerprint Ridge": "Morgan Fingerprints",
        "Combined Ridge": "Descriptors + Fingerprints"
    }

    for _, row in reference.iterrows():

        alpha = row["alpha"]

        comparison_rows.append({
            "model": row["model"],
            "representation": representations.get(row["model"], ""),
            "selection": (
                "" if pd.isna(alpha) else f"alpha {alpha:g}"
            ),
            "MAE": row["MAE"],
            "RMSE": row["RMSE"],
            "R2": row["R2"],
            "source": (
                "EXP-0009 results/best_model_summary.csv"
            )
        })

    comparison_df = pd.DataFrame(comparison_rows)

    comparison_df = comparison_df.sort_values(
        by="MAE",
        ascending=True
    )

    comparison_df.to_csv(
        RESULTS_DIR / "validation_results.csv",
        index=False
    )

    # --------------------------------------------------------
    # 7. Save experiment configuration
    # --------------------------------------------------------

    experiment_info = {
        "experiment": "EXP-0014",
        "title": "Molecular GNN Training Baseline",
        "dataset": "ESOL / Delaney",
        "records": len(dataset),
        "target": "measured log solubility in mols per litre",
        "split_seed": SEED,
        "split_source": (
            "experiments/EXP-0007-scaffold-split-robustness/"
            "final_split_manifest.csv"
        ),
        "split_counts_used": {
            "train": len(train_dataset),
            "validation": len(validation_dataset)
        },
        "test_set_used": False,
        "test_split_loaded": False,
        "torch_seed": SEED,
        "device": str(DEVICE),
        "architecture": {
            "model": "MolecularGNN",
            "node_dim": NODE_DIM,
            "edge_dim": EDGE_DIM,
            "hidden_dim": HIDDEN_DIM,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
            "message_aggregation": "sum at destination node",
            "pooling": "global mean",
            "trainable_parameters": parameter_count
        },
        "optimisation": {
            "optimiser": "Adam",
            "learning_rate": LEARNING_RATE,
            "loss": "MSELoss",
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "shuffle_train": True
        },
        "target_standardisation": {
            "fitted_on": "train split only",
            "mean": target_mean,
            "std": target_std,
            "metrics_reported_in": "original log solubility units"
        },
        "selection_metric": "Validation MAE",
        "best_epoch": best_epoch,
        "best_validation_metrics": best_metrics,
        "torch_version": torch.__version__
    }

    with open(
        RESULTS_DIR / "experiment_config.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(experiment_info, file, indent=4)

    # --------------------------------------------------------
    # 8. Report
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("EXP-0014 TRAINING COMPLETED")
    print("=" * 65)

    print("\nVALIDATION COMPARISON")
    print(
        comparison_df[
            ["model", "selection", "MAE", "RMSE", "R2"]
        ].to_string(index=False)
    )

    print("\nSaved files:")
    print("- results/training_history.csv")
    print("- results/validation_results.csv")
    print("- results/experiment_config.json")
    print("- models/best_model.pt (gitignored)")

    print("\nTEST SPLIT WAS NEVER LOADED.")


if __name__ == "__main__":
    main()
