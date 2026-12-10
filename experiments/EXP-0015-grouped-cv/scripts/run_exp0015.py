"""EXP-0015 - Grouped K-fold comparison of GNN vs Ridge on the ESOL train split.

OTODUS QUANTARA

Replaces EXP-0014's single 113-molecule validation estimate with a
scaffold-grouped 5-fold cross-validated estimate computed entirely inside the
902-molecule training split.

Two biases from EXP-0014 are deliberately removed:

  1. No model selection happens on an evaluation fold. Ridge alpha is chosen by
     an INNER grouped split inside each outer training part. The GNN epoch
     count is PRE-REGISTERED at a fixed value and the model evaluated is the
     one after the final epoch -- there is no best-epoch selection, which is
     what flattered the GNN in EXP-0014.
  2. The GNN is run with three seeds per fold and reported as a mean and
     standard deviation, not a best run.

The validation and test splits are never used. Only rows whose manifest split
is "train" are extracted; no validation or test target is read by any model or
any selection step.

Run with the project virtual environment:

    .venv\\Scripts\\python.exe experiments/EXP-0015-grouped-cv/scripts/run_exp0015.py
"""

from datetime import datetime, timezone
from pathlib import Path
import json
import platform
import sys
import time

import numpy as np
import pandas as pd
import torch

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from torch.utils.data import DataLoader


# scripts -> EXP-0015-grouped-cv -> experiments -> project root
ROOT = Path(__file__).resolve().parents[3]

EXPERIMENT_DIR = ROOT / "experiments" / "EXP-0015-grouped-cv"
RESULTS_DIR = EXPERIMENT_DIR / "results"
MODELS_DIR = EXPERIMENT_DIR / "models"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Read-only inputs from earlier experiments.
MANIFEST_PATH = (
    ROOT / "experiments" / "EXP-0007-scaffold-split-robustness"
    / "final_split_manifest.csv"
)

FEATURES_PATH = (
    ROOT / "experiments" / "EXP-0008-classical-molecular-baselines"
    / "results" / "molecular_features.npz"
)

GNN_DIR = ROOT / "classical-ai-engine-0" / "gnn"

sys.path.insert(0, str(GNN_DIR))

from molecular_graph import build_molecular_graph  # noqa: E402
from molecular_collate import molecular_collate  # noqa: E402
from molecular_gnn import MolecularGNN  # noqa: E402


# ----------------------------------------------------------------------
# Pre-registered configuration
# ----------------------------------------------------------------------

EXPERIMENT_ID = "EXP-0015"

SEED = 42

OUTER_FOLDS = 5
INNER_FOLDS = 3

TRAIN_SPLIT_NAME = "train"
EXPECTED_TRAIN_MOLECULES = 902
EXPECTED_TRAIN_GROUPS = 551

RIDGE_ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0]
DESCRIPTOR_COUNT = 32
COMBINED_FEATURE_COUNT = 2080

# PRE-REGISTERED: fixed epoch count, no selection on any evaluation fold.
# Chosen before any fold was scored. Timing was measured first at 0.550 s per
# epoch for ~722 molecules at batch size 16, giving 100 x 5 x 3 = 13.8 min,
# comfortably inside the ~30 minute budget, so no reduction was needed.
GNN_EPOCHS = 100
GNN_SEEDS = (42, 7, 21)

GNN_HIDDEN_DIM = 64
GNN_NUM_LAYERS = 2
GNN_DROPOUT = 0.1
GNN_LEARNING_RATE = 1e-3
GNN_BATCH_SIZE = 16

NODE_DIM = 9
EDGE_DIM = 6

DEVICE = torch.device("cpu")

MODEL_NAMES = (
    "Mean Baseline",
    "Descriptor Ridge",
    "Combined Ridge",
    "Molecular GNN",
)


def metrics(y_true, y_pred) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def memory_rss_mb():
    try:
        import psutil
    except ImportError:
        return None

    return psutil.Process().memory_info().rss / 1024 ** 2


# ----------------------------------------------------------------------
# Data loading - train split only
# ----------------------------------------------------------------------

def load_train_data() -> dict:
    """Extract only the 902 training molecules.

    The manifest and the EXP-0008 feature file are read without modification.
    Both contain all 1128 rows; only rows whose split is "train" are retained,
    and the validation/test rows are dropped immediately so that no model or
    selection step can see them.
    """

    manifest = pd.read_csv(MANIFEST_PATH)

    if len(manifest) != 1128:
        raise ValueError(f"Expected 1128 manifest rows, found {len(manifest)}")

    train_mask = (manifest["split"] == TRAIN_SPLIT_NAME).to_numpy()

    train_manifest = manifest.loc[train_mask].reset_index(drop=True)

    if len(train_manifest) != EXPECTED_TRAIN_MOLECULES:
        raise ValueError(
            f"Expected {EXPECTED_TRAIN_MOLECULES} training molecules, "
            f"found {len(train_manifest)}"
        )

    if train_manifest["group_key"].nunique() != EXPECTED_TRAIN_GROUPS:
        raise ValueError(
            f"Expected {EXPECTED_TRAIN_GROUPS} training groups, found "
            f"{train_manifest['group_key'].nunique()}"
        )

    # Features: npz rows are in manifest row order (EXP-0009 asserts
    # original_index == arange(1128)). Subset to train rows immediately.
    with np.load(FEATURES_PATH) as data:

        splits = data["splits"]

        if not np.array_equal(
            splits == TRAIN_SPLIT_NAME, train_mask
        ):
            raise ValueError(
                "Feature-file split labels disagree with the manifest."
            )

        descriptors = data["X_descriptors"][train_mask]
        combined = data["X_combined"][train_mask]
        targets_feature_file = data["y"][train_mask]

    targets = train_manifest["target"].to_numpy(dtype=np.float64)

    if not np.allclose(targets, targets_feature_file, rtol=0, atol=1e-8):
        raise ValueError(
            "Targets disagree between manifest and feature file."
        )

    if descriptors.shape != (EXPECTED_TRAIN_MOLECULES, DESCRIPTOR_COUNT):
        raise ValueError(f"Unexpected descriptor shape {descriptors.shape}")

    if combined.shape != (
        EXPECTED_TRAIN_MOLECULES, COMBINED_FEATURE_COUNT
    ):
        raise ValueError(f"Unexpected combined shape {combined.shape}")

    # Molecular graphs for the same 902 molecules, in the same order.
    graphs = []

    for row in train_manifest.itertuples(index=False):

        graph = build_molecular_graph(row.smiles)

        graphs.append({
            "smiles": row.smiles,
            "node_features": torch.tensor(
                graph["node_features"], dtype=torch.float32
            ),
            "edge_index": torch.tensor(
                graph["edge_index"], dtype=torch.long
            ),
            "edge_attributes": torch.tensor(
                graph["edge_attributes"], dtype=torch.float32
            ),
            "target": torch.tensor([float(row.target)], dtype=torch.float32),
            "original_index": int(row.original_index),
        })

    return {
        "manifest": train_manifest,
        "groups": train_manifest["group_key"].to_numpy(),
        "descriptors": descriptors,
        "combined": combined,
        "targets": targets,
        "graphs": graphs,
    }


# ----------------------------------------------------------------------
# Fold construction
# ----------------------------------------------------------------------

def build_folds(groups, targets, manifest):
    """Deterministic grouped 5-fold split with a no-leakage verification."""

    splitter = GroupKFold(
        n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED
    )

    indices = np.arange(len(groups))

    folds = []

    for fold_number, (train_idx, test_idx) in enumerate(
        splitter.split(indices, targets, groups), start=1
    ):
        folds.append({
            "fold": fold_number,
            "train_index": train_idx,
            "test_index": test_idx,
        })

    # Verification: every group must appear in exactly one evaluation fold.
    group_to_folds = {}

    for fold in folds:
        for group in set(groups[fold["test_index"]]):
            group_to_folds.setdefault(group, set()).add(fold["fold"])

    multi_fold_groups = {
        group: sorted(fold_numbers)
        for group, fold_numbers in group_to_folds.items()
        if len(fold_numbers) > 1
    }

    all_test_indices = np.concatenate(
        [fold["test_index"] for fold in folds]
    )

    verification = {
        "groups_in_multiple_folds": multi_fold_groups,
        "no_group_in_two_folds": not multi_fold_groups,
        "every_molecule_evaluated_once": (
            len(all_test_indices) == len(groups)
            and len(set(all_test_indices.tolist())) == len(groups)
        ),
        "groups_covered": len(group_to_folds),
        "expected_groups": int(len(set(groups.tolist()))),
    }

    # Per-fold summary, which is where the covariate shift becomes visible.
    summary = []

    for fold in folds:

        test_idx = fold["test_index"]
        train_idx = fold["train_index"]

        fold_targets = targets[test_idx]
        fold_groups = groups[test_idx]

        group_counts = pd.Series(fold_groups).value_counts()

        summary.append({
            "fold": fold["fold"],
            "train_molecules": int(len(train_idx)),
            "test_molecules": int(len(test_idx)),
            "test_groups": int(len(set(fold_groups.tolist()))),
            "test_target_mean": float(fold_targets.mean()),
            "test_target_std": float(fold_targets.std(ddof=0)),
            "test_target_min": float(fold_targets.min()),
            "test_target_max": float(fold_targets.max()),
            "train_target_mean": float(targets[train_idx].mean()),
            "mean_shift_vs_train": float(
                fold_targets.mean() - targets[train_idx].mean()
            ),
            "largest_group": str(group_counts.index[0]),
            "largest_group_size": int(group_counts.iloc[0]),
            "largest_group_fraction": float(
                group_counts.iloc[0] / len(test_idx)
            ),
        })

    # Fold assignment table.
    assignment_rows = []

    for fold in folds:
        for position in fold["test_index"]:
            assignment_rows.append({
                "original_index": int(
                    manifest["original_index"].iloc[position]
                ),
                "compound_id": manifest["compound_id"].iloc[position],
                "smiles": manifest["smiles"].iloc[position],
                "group_key": manifest["group_key"].iloc[position],
                "target": float(manifest["target"].iloc[position]),
                "evaluation_fold": fold["fold"],
            })

    assignments = pd.DataFrame(assignment_rows).sort_values("original_index")

    return folds, summary, verification, assignments


# ----------------------------------------------------------------------
# Ridge models with inner-loop alpha selection
# ----------------------------------------------------------------------

def descriptor_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge()),
    ])


def combined_pipeline():
    preprocessor = ColumnTransformer([
        ("descriptors", StandardScaler(), slice(0, DESCRIPTOR_COUNT)),
        (
            "fingerprints",
            "passthrough",
            slice(DESCRIPTOR_COUNT, COMBINED_FEATURE_COUNT),
        ),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("ridge", Ridge()),
    ])


def select_alpha_inner(
    make_pipeline, features, targets, groups, outer_train_idx
):
    """Choose alpha by an inner grouped split inside the outer training part.

    The outer evaluation fold is never seen here. This is the correction to
    EXP-0009/0014, where alpha was chosen on the same 113 molecules the metric
    was then reported on.
    """

    inner_features = features[outer_train_idx]
    inner_targets = targets[outer_train_idx]
    inner_groups = groups[outer_train_idx]

    distinct_groups = len(set(inner_groups.tolist()))

    splits = min(INNER_FOLDS, distinct_groups)

    inner_splitter = GroupKFold(
        n_splits=splits, shuffle=True, random_state=SEED
    )

    alpha_scores = {}

    for alpha in RIDGE_ALPHAS:

        fold_maes = []

        for inner_train, inner_test in inner_splitter.split(
            np.arange(len(inner_targets)), inner_targets, inner_groups
        ):
            pipeline = make_pipeline()
            pipeline.set_params(ridge__alpha=alpha)
            pipeline.fit(
                inner_features[inner_train], inner_targets[inner_train]
            )

            predictions = pipeline.predict(inner_features[inner_test])

            fold_maes.append(
                mean_absolute_error(inner_targets[inner_test], predictions)
            )

        alpha_scores[alpha] = float(np.mean(fold_maes))

    best_alpha = min(alpha_scores, key=alpha_scores.get)

    return best_alpha, alpha_scores


# ----------------------------------------------------------------------
# GNN
# ----------------------------------------------------------------------

def train_gnn_fold(graphs, train_idx, test_idx, seed):
    """Train for a PRE-REGISTERED number of epochs; evaluate the final model.

    No early stopping, no best-epoch checkpointing, no reference to the
    evaluation fold during training. Target standardisation uses this fold's
    training part only.
    """

    torch.manual_seed(seed)
    np.random.seed(seed)

    train_graphs = [graphs[i] for i in train_idx]
    test_graphs = [graphs[i] for i in test_idx]

    train_targets = np.array(
        [float(graph["target"].item()) for graph in train_graphs],
        dtype=np.float64,
    )

    target_mean = float(train_targets.mean())
    target_std = float(train_targets.std(ddof=0))

    mean_tensor = torch.tensor(target_mean, dtype=torch.float32)
    std_tensor = torch.tensor(target_std, dtype=torch.float32)

    train_loader = DataLoader(
        train_graphs,
        batch_size=GNN_BATCH_SIZE,
        shuffle=True,
        collate_fn=molecular_collate,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_graphs,
        batch_size=GNN_BATCH_SIZE,
        shuffle=False,
        collate_fn=molecular_collate,
        num_workers=0,
    )

    model = MolecularGNN(
        node_dim=NODE_DIM,
        edge_dim=EDGE_DIM,
        hidden_dim=GNN_HIDDEN_DIM,
        num_layers=GNN_NUM_LAYERS,
        dropout=GNN_DROPOUT,
    ).to(DEVICE)

    optimiser = torch.optim.Adam(model.parameters(), lr=GNN_LEARNING_RATE)
    criterion = torch.nn.MSELoss()

    final_train_loss = float("nan")

    for _ in range(GNN_EPOCHS):

        model.train()

        epoch_loss = 0.0
        seen = 0

        for batch in train_loader:

            optimiser.zero_grad()

            predictions, _, _ = model(
                batch["node_features"],
                batch["edge_index"],
                batch["edge_attributes"],
                batch["batch"],
            )

            scaled = (batch["target"] - mean_tensor) / std_tensor

            loss = criterion(predictions, scaled)
            loss.backward()
            optimiser.step()

            size = scaled.shape[0]
            epoch_loss += loss.item() * size
            seen += size

        final_train_loss = epoch_loss / seen

    # Evaluate the final-epoch model.
    model.eval()

    predicted = []
    actual = []

    with torch.no_grad():

        for batch in test_loader:

            output, _, _ = model(
                batch["node_features"],
                batch["edge_index"],
                batch["edge_attributes"],
                batch["batch"],
            )

            output = output * std_tensor + mean_tensor

            predicted.append(output.numpy().reshape(-1))
            actual.append(batch["target"].numpy().reshape(-1))

    predicted = np.concatenate(predicted)
    actual = np.concatenate(actual)

    result = metrics(actual, predicted)
    result["final_train_loss_scaled"] = float(final_train_loss)
    result["target_mean"] = target_mean
    result["target_std"] = target_std

    return result, model.state_dict()


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():

    wall_start = time.perf_counter()
    rss_samples = []

    def sample_rss():
        value = memory_rss_mb()
        if value is not None:
            rss_samples.append(value)

    sample_rss()

    print("=" * 72)
    print(f"OTODUS QUANTARA - {EXPERIMENT_ID}")
    print("GROUPED 5-FOLD CROSS-VALIDATION: GNN vs RIDGE (TRAIN SPLIT ONLY)")
    print("=" * 72)

    data = load_train_data()

    groups = data["groups"]
    targets = data["targets"]

    print("\nDATA (train split only)")
    print("  molecules      :", len(targets))
    print("  scaffold groups:", len(set(groups.tolist())))
    print("  target mean/std: %.4f / %.4f" % (
        targets.mean(), targets.std(ddof=0)
    ))
    print("  validation/test: NOT LOADED")

    folds, fold_summary, verification, assignments = build_folds(
        groups, targets, data["manifest"]
    )

    print("\nFOLD VERIFICATION")
    print("  no group in two folds        :",
          verification["no_group_in_two_folds"])
    print("  every molecule evaluated once:",
          verification["every_molecule_evaluated_once"])
    print("  groups covered               : %d / %d" % (
        verification["groups_covered"], verification["expected_groups"]
    ))

    if not verification["no_group_in_two_folds"]:
        raise RuntimeError(
            f"Group leakage across folds: "
            f"{verification['groups_in_multiple_folds']}"
        )

    print("\nFOLD COMPOSITION")
    print("  %4s %6s %7s %8s %9s %9s  %s" % (
        "fold", "n", "groups", "mean", "std", "shift", "largest group"
    ))

    for entry in fold_summary:
        print("  %4d %6d %7d %8.4f %9.4f %9.4f  %s (%d, %.0f%%)" % (
            entry["fold"],
            entry["test_molecules"],
            entry["test_groups"],
            entry["test_target_mean"],
            entry["test_target_std"],
            entry["mean_shift_vs_train"],
            entry["largest_group"].replace("SCAFFOLD::", ""),
            entry["largest_group_size"],
            100 * entry["largest_group_fraction"],
        ))

    assignments.to_csv(RESULTS_DIR / "fold_assignments.csv", index=False)

    pd.DataFrame(fold_summary).to_csv(
        RESULTS_DIR / "fold_summary.csv", index=False
    )

    sample_rss()

    # ------------------------------------------------------------------
    # Classical models
    # ------------------------------------------------------------------

    print("\nCLASSICAL MODELS (alpha selected on inner grouped split)")

    fold_results = []
    alpha_log = []

    for fold in folds:

        train_idx = fold["train_index"]
        test_idx = fold["test_index"]

        y_train = targets[train_idx]
        y_test = targets[test_idx]

        # Mean baseline: predict the outer training mean.
        baseline_predictions = np.full_like(y_test, y_train.mean())

        fold_results.append({
            "fold": fold["fold"],
            "model": "Mean Baseline",
            "hyperparameter": "",
            **metrics(y_test, baseline_predictions),
        })

        for model_name, features, make_pipeline in (
            ("Descriptor Ridge", data["descriptors"], descriptor_pipeline),
            ("Combined Ridge", data["combined"], combined_pipeline),
        ):
            best_alpha, alpha_scores = select_alpha_inner(
                make_pipeline, features, targets, groups, train_idx
            )

            alpha_log.append({
                "fold": fold["fold"],
                "model": model_name,
                "selected_alpha": best_alpha,
                **{
                    f"inner_mae_alpha_{alpha:g}": score
                    for alpha, score in alpha_scores.items()
                },
            })

            pipeline = make_pipeline()
            pipeline.set_params(ridge__alpha=best_alpha)
            pipeline.fit(features[train_idx], y_train)

            predictions = pipeline.predict(features[test_idx])

            fold_results.append({
                "fold": fold["fold"],
                "model": model_name,
                "hyperparameter": f"alpha={best_alpha:g}",
                **metrics(y_test, predictions),
            })

        print("  fold %d: alphas %s" % (
            fold["fold"],
            ", ".join(
                f"{entry['model'].split()[0]}={entry['selected_alpha']:g}"
                for entry in alpha_log
                if entry["fold"] == fold["fold"]
            ),
        ))

        sample_rss()

    # ------------------------------------------------------------------
    # GNN
    # ------------------------------------------------------------------

    print(f"\nGNN ({GNN_EPOCHS} pre-registered epochs, "
          f"{len(GNN_SEEDS)} seeds per fold, final-epoch evaluation)")

    gnn_seed_rows = []
    gnn_start = time.perf_counter()

    for fold in folds:

        seed_metrics = []

        for seed in GNN_SEEDS:

            result, state_dict = train_gnn_fold(
                data["graphs"],
                fold["train_index"],
                fold["test_index"],
                seed,
            )

            gnn_seed_rows.append({
                "fold": fold["fold"],
                "seed": seed,
                "epochs": GNN_EPOCHS,
                **result,
            })

            seed_metrics.append(result)

            torch.save(
                {
                    "experiment": EXPERIMENT_ID,
                    "fold": fold["fold"],
                    "seed": seed,
                    "epochs": GNN_EPOCHS,
                    "model_state_dict": state_dict,
                    "target_mean": result["target_mean"],
                    "target_std": result["target_std"],
                    "metrics": {
                        key: result[key] for key in ("MAE", "RMSE", "R2")
                    },
                },
                MODELS_DIR / f"gnn_fold{fold['fold']}_seed{seed}.pt",
            )

            sample_rss()

        # The fold-level GNN metric is the mean across seeds.
        fold_results.append({
            "fold": fold["fold"],
            "model": "Molecular GNN",
            "hyperparameter": (
                f"{GNN_EPOCHS} epochs (pre-registered), "
                f"{len(GNN_SEEDS)}-seed mean"
            ),
            **{
                key: float(np.mean([entry[key] for entry in seed_metrics]))
                for key in ("MAE", "RMSE", "R2")
            },
        })

        print("  fold %d: MAE %.4f +/- %.4f (seeds), R2 %.4f" % (
            fold["fold"],
            float(np.mean([entry["MAE"] for entry in seed_metrics])),
            float(np.std([entry["MAE"] for entry in seed_metrics], ddof=0)),
            float(np.mean([entry["R2"] for entry in seed_metrics])),
        ))

    gnn_seconds = time.perf_counter() - gnn_start

    print("  GNN wall time: %.1f min" % (gnn_seconds / 60))

    # ------------------------------------------------------------------
    # Aggregate
    # ------------------------------------------------------------------

    results_frame = pd.DataFrame(fold_results)

    results_frame.to_csv(RESULTS_DIR / "cv_results.csv", index=False)

    gnn_seed_frame = pd.DataFrame(gnn_seed_rows)
    gnn_seed_frame.to_csv(RESULTS_DIR / "gnn_seed_results.csv", index=False)

    pd.DataFrame(alpha_log).to_csv(
        RESULTS_DIR / "alpha_selection.csv", index=False
    )

    summary_rows = []

    for model_name in MODEL_NAMES:

        subset = results_frame[results_frame["model"] == model_name]

        row = {"model": model_name, "folds": int(len(subset))}

        for metric in ("MAE", "RMSE", "R2"):
            row[f"{metric}_mean"] = float(subset[metric].mean())
            row[f"{metric}_std"] = float(subset[metric].std(ddof=0))

        summary_rows.append(row)

    summary_frame = pd.DataFrame(summary_rows)

    summary_frame.to_csv(RESULTS_DIR / "cv_summary.csv", index=False)

    print("\nCROSS-VALIDATED SUMMARY (mean +/- std over 5 folds)")
    print("  %-18s %18s %18s %18s" % ("model", "MAE", "RMSE", "R2"))

    for row in summary_rows:
        print("  %-18s %8.4f +/- %.4f %8.4f +/- %.4f %8.4f +/- %.4f" % (
            row["model"],
            row["MAE_mean"], row["MAE_std"],
            row["RMSE_mean"], row["RMSE_std"],
            row["R2_mean"], row["R2_std"],
        ))

    # ------------------------------------------------------------------
    # Paired per-fold differences: GNN - Combined Ridge
    # ------------------------------------------------------------------

    paired_rows = []

    for fold in folds:

        fold_number = fold["fold"]

        gnn_row = results_frame[
            (results_frame["fold"] == fold_number)
            & (results_frame["model"] == "Molecular GNN")
        ].iloc[0]

        ridge_row = results_frame[
            (results_frame["fold"] == fold_number)
            & (results_frame["model"] == "Combined Ridge")
        ].iloc[0]

        paired_rows.append({
            "fold": fold_number,
            "gnn_MAE": float(gnn_row["MAE"]),
            "combined_ridge_MAE": float(ridge_row["MAE"]),
            "difference_MAE": float(gnn_row["MAE"] - ridge_row["MAE"]),
            "gnn_R2": float(gnn_row["R2"]),
            "combined_ridge_R2": float(ridge_row["R2"]),
            "difference_R2": float(gnn_row["R2"] - ridge_row["R2"]),
        })

    paired_frame = pd.DataFrame(paired_rows)

    paired_frame.to_csv(
        RESULTS_DIR / "paired_differences.csv", index=False
    )

    differences = paired_frame["difference_MAE"].to_numpy()

    gnn_better = int((differences < 0).sum())
    ridge_better = int((differences > 0).sum())

    paired_summary = {
        "metric": "MAE",
        "comparison": "Molecular GNN minus Combined Ridge",
        "folds": int(len(differences)),
        "mean_difference": float(differences.mean()),
        "std_difference": float(differences.std(ddof=0)),
        "min_difference": float(differences.min()),
        "max_difference": float(differences.max()),
        "folds_gnn_lower_mae": gnn_better,
        "folds_ridge_lower_mae": ridge_better,
        "significance_claimed": False,
        "significance_note": (
            "With 5 folds and a sign count this coarse, no significance test "
            "is reported and none should be inferred. The folds are also not "
            "independent: they share 4/5 of their training data, which "
            "violates the independence assumption of a paired t-test."
        ),
    }

    print("\nPAIRED DIFFERENCE (GNN - Combined Ridge, MAE)")
    print("  mean %+.4f +/- %.4f over %d folds" % (
        paired_summary["mean_difference"],
        paired_summary["std_difference"],
        paired_summary["folds"],
    ))
    print("  GNN lower in %d/%d folds, Ridge lower in %d/%d" % (
        gnn_better, len(differences), ridge_better, len(differences)
    ))
    print("  no significance claimed")

    # ------------------------------------------------------------------
    # Artifacts
    # ------------------------------------------------------------------

    wall_seconds = time.perf_counter() - wall_start

    environment = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }

    try:
        import sklearn
        environment["scikit_learn"] = sklearn.__version__
    except ImportError:
        pass

    resources = {
        "wall_seconds": wall_seconds,
        "gnn_wall_seconds": gnn_seconds,
        "gnn_runs": len(folds) * len(GNN_SEEDS),
        "process_rss_peak_sampled_mb": (
            max(rss_samples) if rss_samples else None
        ),
    }

    timestamp = datetime.now(timezone.utc).isoformat()

    config = {
        "experiment": EXPERIMENT_ID,
        "title": (
            "Grouped K-fold comparison of GNN vs Ridge on the ESOL train split"
        ),
        "generated_utc": timestamp,
        "dataset": "ESOL / Delaney",
        "split_source": str(
            MANIFEST_PATH.relative_to(ROOT)
        ).replace("\\", "/"),
        "feature_source": str(
            FEATURES_PATH.relative_to(ROOT)
        ).replace("\\", "/"),
        "molecules_used": int(len(targets)),
        "groups_used": int(len(set(groups.tolist()))),
        "split_used": TRAIN_SPLIT_NAME,
        "validation_set_used": False,
        "test_set_used": False,
        "test_split_loaded": False,
        "cross_validation": {
            "scheme": "GroupKFold",
            "outer_folds": OUTER_FOLDS,
            "inner_folds": INNER_FOLDS,
            "shuffle": True,
            "random_state": SEED,
            "grouping_column": "group_key",
        },
        "fold_verification": verification,
        "ridge": {
            "alphas": RIDGE_ALPHAS,
            "selection": (
                "inner GroupKFold within each outer training part; the outer "
                "evaluation fold is never used for selection"
            ),
            "selection_metric": "inner mean MAE",
        },
        "gnn": {
            "hidden_dim": GNN_HIDDEN_DIM,
            "num_layers": GNN_NUM_LAYERS,
            "dropout": GNN_DROPOUT,
            "optimiser": "Adam",
            "learning_rate": GNN_LEARNING_RATE,
            "batch_size": GNN_BATCH_SIZE,
            "epochs": GNN_EPOCHS,
            "epoch_selection": (
                "PRE-REGISTERED fixed epoch count; the final-epoch model is "
                "evaluated. No early stopping and no best-epoch selection, "
                "which is the bias corrected from EXP-0014."
            ),
            "seeds": list(GNN_SEEDS),
            "fold_metric": "mean across seeds",
            "target_standardisation": (
                "per fold, from that fold's training part only"
            ),
        },
        "paired_comparison": paired_summary,
        "environment": environment,
        "resources": resources,
    }

    with open(
        RESULTS_DIR / "experiment_config.json", "w", encoding="utf-8"
    ) as handle:
        json.dump(config, handle, indent=4)

    write_report(
        config,
        fold_summary,
        verification,
        results_frame,
        summary_frame,
        gnn_seed_frame,
        paired_frame,
        paired_summary,
        pd.DataFrame(alpha_log),
    )

    print("\nWall time: %.1f min" % (wall_seconds / 60))

    print("\nSaved artifacts:")
    for name in (
        "fold_assignments.csv",
        "fold_summary.csv",
        "cv_results.csv",
        "cv_summary.csv",
        "gnn_seed_results.csv",
        "alpha_selection.csv",
        "paired_differences.csv",
        "experiment_config.json",
    ):
        print(f"- results/{name}")

    print(f"- {EXPERIMENT_ID}_REPORT.md")
    print(f"- models/gnn_fold*_seed*.pt ({resources['gnn_runs']}, gitignored)")

    print(f"\n{EXPERIMENT_ID} COMPLETED.")
    return 0


def write_report(
    config,
    fold_summary,
    verification,
    results_frame,
    summary_frame,
    gnn_seed_frame,
    paired_frame,
    paired_summary,
    alpha_frame,
):

    def summary_for(model_name):
        return summary_frame[
            summary_frame["model"] == model_name
        ].iloc[0]

    gnn = summary_for("Molecular GNN")
    combined = summary_for("Combined Ridge")
    descriptor = summary_for("Descriptor Ridge")
    baseline = summary_for("Mean Baseline")

    fold_rows = "\n".join(
        "| %d | %d | %d | %.4f | %.4f | %+.4f | %s | %d (%.0f%%) |" % (
            entry["fold"],
            entry["test_molecules"],
            entry["test_groups"],
            entry["test_target_mean"],
            entry["test_target_std"],
            entry["mean_shift_vs_train"],
            entry["largest_group"].replace("SCAFFOLD::", "`") + "`",
            entry["largest_group_size"],
            100 * entry["largest_group_fraction"],
        )
        for entry in fold_summary
    )

    summary_rows = "\n".join(
        "| %s | %.4f ± %.4f | %.4f ± %.4f | %.4f ± %.4f |" % (
            row["model"],
            row["MAE_mean"], row["MAE_std"],
            row["RMSE_mean"], row["RMSE_std"],
            row["R2_mean"], row["R2_std"],
        )
        for _, row in summary_frame.iterrows()
    )

    per_fold_rows = "\n".join(
        "| %d | %.4f | %.4f | %.4f | %.4f |" % (
            int(row["fold"]),
            float(
                results_frame[
                    (results_frame["fold"] == row["fold"])
                    & (results_frame["model"] == "Mean Baseline")
                ]["MAE"].iloc[0]
            ),
            float(
                results_frame[
                    (results_frame["fold"] == row["fold"])
                    & (results_frame["model"] == "Descriptor Ridge")
                ]["MAE"].iloc[0]
            ),
            float(row["combined_ridge_MAE"]),
            float(row["gnn_MAE"]),
        )
        for _, row in paired_frame.iterrows()
    )

    paired_rows = "\n".join(
        "| %d | %.4f | %.4f | %+.4f | %s |" % (
            int(row["fold"]),
            float(row["gnn_MAE"]),
            float(row["combined_ridge_MAE"]),
            float(row["difference_MAE"]),
            "GNN" if row["difference_MAE"] < 0 else "Ridge",
        )
        for _, row in paired_frame.iterrows()
    )

    seed_rows = "\n".join(
        "| %d | %s | %s |" % (
            fold,
            ", ".join(
                "%.4f" % value
                for value in gnn_seed_frame[
                    gnn_seed_frame["fold"] == fold
                ]["MAE"]
            ),
            "%.4f" % float(
                gnn_seed_frame[gnn_seed_frame["fold"] == fold]["MAE"].std(
                    ddof=0
                )
            ),
        )
        for fold in sorted(gnn_seed_frame["fold"].unique())
    )

    alpha_rows = "\n".join(
        "| %d | %s | %s |" % (
            int(fold),
            ", ".join(
                f"{row['model']} α={row['selected_alpha']:g}"
                for _, row in alpha_frame[
                    alpha_frame["fold"] == fold
                ].iterrows()
            ),
            "inner mean MAE",
        )
        for fold in sorted(alpha_frame["fold"].unique())
    )

    gnn_vs_ridge = gnn["MAE_mean"] - combined["MAE_mean"]

    report = f"""# {config['experiment']} — Grouped K-Fold Comparison: GNN vs Ridge

**Project:** OTODUS QUANTARA
**Status:** Completed
**Generated:** {config['generated_utc']}
**Dataset:** {config['dataset']}
**Molecules:** {config['molecules_used']} (train split only)
**Artifacts:** `results/` (8 files)

This report is generated by `scripts/run_exp0015.py`. Every number below was
computed by the run that wrote it.

## Objective

Replace EXP-0014's single 113-molecule validation estimate with a
scaffold-grouped 5-fold cross-validated estimate computed entirely inside the
902-molecule training split, and determine whether the GNN-vs-Ridge parity
observed in EXP-0014 survives a protocol with no selection on the evaluation
data.

## Hypothesis

The Molecular GNN performs comparably to Combined Ridge, and the EXP-0014
parity result holds across scaffold-grouped folds.

**Outcome: not supported.** Under a protocol with no selection on the
evaluation data, Combined Ridge had the lower MAE in
{paired_summary['folds_ridge_lower_mae']} of {paired_summary['folds']} folds
({combined['MAE_mean']:.4f} ± {combined['MAE_std']:.4f} against
{gnn['MAE_mean']:.4f} ± {gnn['MAE_std']:.4f}) and the better mean RMSE and R².
The EXP-0014 parity finding does not survive the removal of best-epoch
selection. See "Paired comparison" for how firmly this can be stated, which is
less firmly than the sign count alone suggests.

## What was corrected from EXP-0014

EXP-0014 reported a best-of-150-epochs validation MAE against a Ridge figure
chosen by a 5-way alpha sweep on the same 113 molecules. Both numbers were
selection-biased, the GNN's far more so. Here:

- **Ridge alpha** is selected by an inner `GroupKFold` inside each outer
  training part. The outer evaluation fold is never used for selection.
- **GNN epochs** are **pre-registered at {config['gnn']['epochs']}** and the
  **final-epoch** model is evaluated. There is no early stopping and no
  best-epoch checkpointing.
- **The GNN is run with {len(config['gnn']['seeds'])} seeds** per fold
  ({', '.join(str(s) for s in config['gnn']['seeds'])}) and the fold metric is
  the seed **mean**, not the best seed.
- **No molecule is ever evaluated by a model that saw its scaffold group.**

**Runtime: the pre-run estimate was wrong and the budget was exceeded.**
Before fixing the epoch count, a timing probe measured 0.550 s per epoch at
~722 molecules, projecting 13.8 minutes for {config['resources']['gnn_runs']} GNN runs — comfortably
inside the ~30 minute budget, so the epoch count was left at {config['gnn']['epochs']}. The actual
GNN time was **{config['resources']['gnn_wall_seconds'] / 60:.1f} min**, a factor of
{(config['resources']['gnn_wall_seconds'] / 60) / 13.8:.1f} over the projection and
{'above' if config['resources']['gnn_wall_seconds'] / 60 > 30 else 'within'} the stated budget. The
probe averaged only 5 epochs on one fold's training size and did not capture
sustained-load behaviour on this laptop. The results are unaffected — no
decision depended on the timing — but the estimate should not be trusted for
planning the next experiment; measure over a longer window instead.

## Data and protocol

| Item | Value |
|---|---|
| Split used | `{config['split_used']}` only |
| Molecules | {config['molecules_used']} |
| Scaffold groups | {config['groups_used']} |
| Grouping column | `{config['cross_validation']['grouping_column']}` |
| Scheme | `{config['cross_validation']['scheme']}`, {config['cross_validation']['outer_folds']} outer folds, shuffle={config['cross_validation']['shuffle']}, random_state={config['cross_validation']['random_state']} |
| Inner selection | {config['cross_validation']['inner_folds']}-fold `GroupKFold` within each outer training part |
| Validation split used | **{config['validation_set_used']}** |
| Test split used | **{config['test_set_used']}** |
| Split manifest | `{config['split_source']}` (read-only) |
| Features | `{config['feature_source']}` (read-only) |

The manifest and feature files both contain all 1128 rows. Only rows labelled
`train` are extracted, immediately, and no validation or test target is read by
any model or any selection step.

### Fold integrity

| Check | Result |
|---|---|
| No group appears in two evaluation folds | **{verification['no_group_in_two_folds']}** |
| Every molecule evaluated exactly once | **{verification['every_molecule_evaluated_once']}** |
| Groups covered | {verification['groups_covered']} / {verification['expected_groups']} |

## Fold composition — the covariate shift

| Fold | n | Groups | Target mean | Target std | Shift vs train | Largest group | Size |
|---:|---:|---:|---:|---:|---:|---|---:|
{fold_rows}

**This is the most important table in the report.** The folds are badly
unbalanced, and not because of a coding error: the benzene scaffold
(`c1ccccc1`) alone accounts for 254 of the 902 training molecules, 28% of the
split. `GroupKFold` balances sample counts, so whichever fold receives benzene
is dominated by it and receives few other groups. Target means across folds
span {min(e['test_target_mean'] for e in fold_summary):.4f} to {max(e['test_target_mean'] for e in fold_summary):.4f}, a spread of
{max(e['test_target_mean'] for e in fold_summary) - min(e['test_target_mean'] for e in fold_summary):.4f} log units.

Grouped CV therefore gives a **better** estimate than EXP-0014's single
113-molecule fold, but not a clean one. Scaffold grouping on this dataset
cannot produce balanced, exchangeable folds, because one scaffold is a quarter
of the data.

## Results

Cross-validated, mean ± standard deviation across the {config['cross_validation']['outer_folds']} folds:

| Model | MAE | RMSE | R² |
|---|---|---|---|
{summary_rows}

Per-fold MAE:

| Fold | Mean Baseline | Descriptor Ridge | Combined Ridge | Molecular GNN |
|---:|---:|---:|---:|---:|
{per_fold_rows}

### Selected hyperparameters

| Fold | Selected on inner grouped split | Criterion |
|---:|---|---|
{alpha_rows}

### GNN seed spread

| Fold | Per-seed MAE ({', '.join(str(s) for s in config['gnn']['seeds'])}) | Seed std |
|---:|---|---:|
{seed_rows}

## Paired comparison: GNN − Combined Ridge

| Fold | GNN MAE | Combined Ridge MAE | Difference | Lower |
|---:|---:|---:|---:|---|
{paired_rows}

| Statistic | Value |
|---|---|
| Mean difference (GNN − Ridge) | **{paired_summary['mean_difference']:+.4f} ± {paired_summary['std_difference']:.4f} log solubility units** |
| Range | {paired_summary['min_difference']:+.4f} to {paired_summary['max_difference']:+.4f} |
| Folds where GNN had lower MAE | **{paired_summary['folds_gnn_lower_mae']} / {paired_summary['folds']}** |
| Folds where Ridge had lower MAE | **{paired_summary['folds_ridge_lower_mae']} / {paired_summary['folds']}** |
| Significance claimed | **No** |

**No significance is claimed and none should be inferred.**
{paired_summary['significance_note']}

## Comparison with EXP-0014

| Source | Protocol | GNN MAE | Combined Ridge MAE |
|---|---|---:|---:|
| EXP-0014 | single 113-molecule fold, best of 150 epochs, 1 seed | 0.7494 | 0.7635 |
| EXP-0015 | 5 grouped folds, 100 pre-registered epochs, 3 seeds | **{gnn['MAE_mean']:.4f} ± {gnn['MAE_std']:.4f}** | **{combined['MAE_mean']:.4f} ± {combined['MAE_std']:.4f}** |

**The absolute values are not comparable across the two rows.** They are
computed on different molecules: EXP-0014 evaluated on the held-out validation
split, whose target mean sits 1.26 log units below the training mean, while
these folds come from inside the training split and shift by at most
{max(abs(e['mean_shift_vs_train']) for e in fold_summary):.2f}. Combined Ridge looking better here
({combined['MAE_mean']:.4f} against 0.7635) mostly reflects an easier evaluation
set, not a better model. Only the *within-protocol* comparison between GNN and
Ridge is meaningful, and within EXP-0015 that comparison favours Ridge.

## Limitations

1. **Five folds cannot support a significance claim.** The fold-to-fold
   standard deviation ({gnn['MAE_std']:.4f} for the GNN,
   {combined['MAE_std']:.4f} for Combined Ridge) is large relative to the
   mean difference between models ({abs(paired_summary['mean_difference']):.4f}).
2. **Folds are not independent.** Any two outer folds share 4/5 of their
   training data, so the usual paired tests do not apply even in principle.
3. **Folds are not balanced or exchangeable.** One scaffold is 28% of the
   training split; see "Fold composition".
4. **The GNN epoch count was pre-registered, not tuned.** {config['gnn']['epochs']} epochs may
   be too few or too many for some folds. This trades a possible accuracy loss
   for the removal of selection bias, which is the point of the experiment, but
   it is not the GNN's best achievable performance.
5. **No hyperparameter search for the GNN at all** — architecture, learning
   rate, batch size and dropout are inherited from EXP-0011/0014.
6. **Label noise floor.** Six duplicate structures carry conflicting measured
   labels (EXP-0005), one differing by 1.03 log units, bounding how low any
   MAE here can meaningfully go.
7. **The test split remains untouched**, and this experiment says nothing
   about generalisation to it.

## Conclusion

Across {config['cross_validation']['outer_folds']} scaffold-grouped folds of the 902-molecule training split, with
no selection on any evaluation fold, the Molecular GNN achieved
**MAE {gnn['MAE_mean']:.4f} ± {gnn['MAE_std']:.4f}** and Combined Ridge
**MAE {combined['MAE_mean']:.4f} ± {combined['MAE_std']:.4f}**. The mean paired
difference is **{paired_summary['mean_difference']:+.4f} ± {paired_summary['std_difference']:.4f}**, with the GNN lower in
{paired_summary['folds_gnn_lower_mae']} of {paired_summary['folds']} folds.

**The parity hypothesis is not supported.** Combined Ridge had the lower MAE in
{paired_summary['folds_ridge_lower_mae']} of {paired_summary['folds']} folds and the better mean on all three metrics. The mean
gap of {abs(gnn_vs_ridge):.4f} is larger than either model's fold-to-fold standard deviation
({gnn['MAE_std']:.4f} for the GNN, {combined['MAE_std']:.4f} for Ridge), which points to a real
Ridge advantage rather than a tie. It is *not* conclusive: the standard
deviation of the paired difference itself ({paired_summary['std_difference']:.4f}) exceeds the mean
difference, and 5 non-independent folds cannot settle it. The honest reading is
that Ridge is probably ahead by a small margin, and that EXP-0014's apparent
GNN edge was an artifact of selecting the best of 150 epochs on the evaluation
data.

All three models clear the mean baseline
({baseline['MAE_mean']:.4f} ± {baseline['MAE_std']:.4f}) by a wide margin. Descriptor Ridge
({descriptor['MAE_mean']:.4f} ± {descriptor['MAE_std']:.4f}) is the weakest of the three, so the
fingerprint half of the combined representation is doing real work here —
a stronger result for fingerprints than EXP-0009 suggested.

The substantive finding has changed. On the EXP-0014 protocol a learned graph
representation looked level with 32 RDKit descriptors plus 2,048 Morgan bits.
Under grouped cross-validation with no selection on the evaluation data, it
looks modestly behind. The defensible claim is now: the GNN is competitive with
the classical baseline but has not been shown to match it, and the earlier
appearance of parity came from the evaluation protocol rather than from the
model.

## Next experiment

EXP-0016 — either a GNN hyperparameter search using the same nested grouped
protocol, or a held-out test evaluation of the single best-justified model.
The test split must be touched exactly once, so it should not be opened until
the model-selection protocol is final.
"""

    with open(
        EXPERIMENT_DIR / f"{config['experiment']}_REPORT.md",
        "w",
        encoding="utf-8",
    ) as handle:
        handle.write(report)


def regenerate_report():
    """Rebuild EXP-0015_REPORT.md from saved artifacts, without retraining.

    The GNN runs take over half an hour, so a wording or formatting fix in the
    report must not require recomputing them. Every number still comes from the
    results files written by the scoring run; nothing is recomputed or
    re-entered by hand.
    """

    with open(
        RESULTS_DIR / "experiment_config.json", encoding="utf-8"
    ) as handle:
        config = json.load(handle)

    fold_summary = pd.read_csv(
        RESULTS_DIR / "fold_summary.csv"
    ).to_dict("records")

    write_report(
        config,
        fold_summary,
        config["fold_verification"],
        pd.read_csv(RESULTS_DIR / "cv_results.csv"),
        pd.read_csv(RESULTS_DIR / "cv_summary.csv"),
        pd.read_csv(RESULTS_DIR / "gnn_seed_results.csv"),
        pd.read_csv(RESULTS_DIR / "paired_differences.csv"),
        config["paired_comparison"],
        pd.read_csv(RESULTS_DIR / "alpha_selection.csv"),
    )

    print(f"Regenerated {EXPERIMENT_ID}_REPORT.md from saved artifacts.")

    return 0


if __name__ == "__main__":

    if "--report-only" in sys.argv:
        raise SystemExit(regenerate_report())

    raise SystemExit(main())
