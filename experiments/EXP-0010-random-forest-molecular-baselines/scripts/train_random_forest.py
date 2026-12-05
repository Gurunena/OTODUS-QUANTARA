
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# OTODUS QUANTARA - EXP-0010
# RANDOM FOREST MOLECULAR BASELINES
# ============================================================

SEED = 42
N_ESTIMATORS = 200

# Compact initial hyperparameter search
CONFIGURATIONS = [
    {"max_features": "sqrt", "min_samples_leaf": 1},
    {"max_features": "sqrt", "min_samples_leaf": 2},
    {"max_features": 0.5, "min_samples_leaf": 1},
    {"max_features": 0.5, "min_samples_leaf": 2},
]

ROOT = Path(__file__).resolve().parents[3]

FEATURE_DIR = (
    ROOT / "experiments" /
    "EXP-0008-classical-molecular-baselines" /
    "results"
)

EXPERIMENT_DIR = (
    ROOT / "experiments" /
    "EXP-0010-random-forest-molecular-baselines"
)

RESULTS_DIR = EXPERIMENT_DIR / "results"
MODELS_DIR = EXPERIMENT_DIR / "models"

FEATURE_FILE = FEATURE_DIR / "molecular_features.npz"
METADATA_FILE = FEATURE_DIR / "feature_metadata.csv"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def calculate_metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred))
    }


def main():

    print("=" * 65)
    print("OTODUS QUANTARA - EXP-0010")
    print("RANDOM FOREST MOLECULAR BASELINES")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Load prepared features
    # --------------------------------------------------------

    data = np.load(FEATURE_FILE)

    X_desc = data["X_descriptors"]
    X_fp = data["X_fingerprints"]
    X_combined = data["X_combined"]

    y = data["y"]
    splits = data["splits"]

    metadata = pd.read_csv(METADATA_FILE)

    # --------------------------------------------------------
    # 2. Data integrity verification
    # --------------------------------------------------------

    assert X_desc.shape == (1128, 32)
    assert X_fp.shape == (1128, 2048)
    assert X_combined.shape == (1128, 2080)
    assert y.shape == (1128,)

    assert np.isfinite(X_desc).all()
    assert np.isfinite(X_combined).all()
    assert np.isfinite(y).all()

    assert np.array_equal(
        splits,
        metadata["split"].to_numpy()
    )

    assert np.array_equal(
        metadata["original_index"].to_numpy(),
        np.arange(1128)
    )

    assert metadata["seed"].nunique() == 1
    assert metadata["seed"].iloc[0] == SEED

    split_counts = metadata["split"].value_counts().to_dict()

    assert split_counts == {
        "train": 902,
        "validation": 113,
        "test": 113
    }

    print("\nDATA INTEGRITY: PASS")
    print("Dataset records:", len(y))
    print("Split distribution:", split_counts)
    print("Split seed:", SEED)

    # --------------------------------------------------------
    # 3. Separate training and validation sets
    # --------------------------------------------------------

    train_mask = splits == "train"
    val_mask = splits == "validation"

    y_train = y[train_mask]
    y_val = y[val_mask]

    representations = {
        "Descriptors": (
            X_desc[train_mask],
            X_desc[val_mask]
        ),
        "Morgan Fingerprints": (
            X_fp[train_mask],
            X_fp[val_mask]
        ),
        "Combined": (
            X_combined[train_mask],
            X_combined[val_mask]
        )
    }

    print("\nTraining records:", len(y_train))
    print("Validation records:", len(y_val))
    print("Test records: 113 (RESERVED)")

    # --------------------------------------------------------
    # 4. Mean baseline
    # --------------------------------------------------------

    baseline = DummyRegressor(strategy="mean")

    baseline.fit(
        np.zeros((len(y_train), 1)),
        y_train
    )

    baseline_predictions = baseline.predict(
        np.zeros((len(y_val), 1))
    )

    baseline_metrics = calculate_metrics(
        y_val,
        baseline_predictions
    )

    print("\nMEAN BASELINE")
    print(baseline_metrics)

    results = [{
        "model": "Mean Baseline",
        "representation": "None",
        "n_estimators": None,
        "max_features": None,
        "min_samples_leaf": None,
        **baseline_metrics
    }]

    best_models = {}

    # --------------------------------------------------------
    # 5. Random Forest experiments
    # --------------------------------------------------------

    for representation, (X_train, X_val) in representations.items():

        print("\n" + "=" * 65)
        print(f"RANDOM FOREST - {representation.upper()}")
        print("=" * 65)

        best_mae = float("inf")
        best_model = None
        best_config = None
        best_metrics = None

        for config_number, config in enumerate(
            CONFIGURATIONS, start=1
        ):

            model = RandomForestRegressor(
                n_estimators=N_ESTIMATORS,
                max_features=config["max_features"],
                min_samples_leaf=config["min_samples_leaf"],
                random_state=SEED,
                n_jobs=-1
            )

            model.fit(X_train, y_train)

            predictions = model.predict(X_val)

            metrics = calculate_metrics(
                y_val,
                predictions
            )

            max_features_label = str(
                config["max_features"]
            )

            print(
                f"\nConfiguration {config_number}"
            )
            print("max_features:", max_features_label)
            print(
                "min_samples_leaf:",
                config["min_samples_leaf"]
            )
            print(
                f"MAE: {metrics['MAE']:.4f} | "
                f"RMSE: {metrics['RMSE']:.4f} | "
                f"R2: {metrics['R2']:.4f}"
            )

            results.append({
                "model": "Random Forest",
                "representation": representation,
                "n_estimators": N_ESTIMATORS,
                "max_features": max_features_label,
                "min_samples_leaf": config["min_samples_leaf"],
                **metrics
            })

            if metrics["MAE"] < best_mae:

                best_mae = metrics["MAE"]
                best_model = model
                best_config = config.copy()
                best_metrics = metrics.copy()

        # Save the best model for this representation

        model_filename = (
            representation.lower()
            .replace(" ", "_")
            + "_random_forest.joblib"
        )

        joblib.dump(
            best_model,
            MODELS_DIR / model_filename
        )

        best_models[representation] = {
            "configuration": best_config,
            **best_metrics
        }

        print("\nBEST CONFIGURATION")
        print(best_config)
        print("Best validation metrics:", best_metrics)

    # --------------------------------------------------------
    # 6. Save all validation results
    # --------------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="MAE",
        ascending=True
    )

    results_df.to_csv(
        RESULTS_DIR / "validation_results.csv",
        index=False
    )

    # --------------------------------------------------------
    # 7. Save best-model summary
    # --------------------------------------------------------

    summary_rows = [{
        "model": "Mean Baseline",
        "representation": "None",
        "n_estimators": None,
        "max_features": None,
        "min_samples_leaf": None,
        **baseline_metrics
    }]

    for representation, info in best_models.items():

        summary_rows.append({
            "model": "Random Forest",
            "representation": representation,
            "n_estimators": N_ESTIMATORS,
            "max_features": str(
                info["configuration"]["max_features"]
            ),
            "min_samples_leaf": (
                info["configuration"]["min_samples_leaf"]
            ),
            "MAE": info["MAE"],
            "RMSE": info["RMSE"],
            "R2": info["R2"]
        })

    summary_df = pd.DataFrame(summary_rows)

    summary_df.to_csv(
        RESULTS_DIR / "best_model_summary.csv",
        index=False
    )

    # --------------------------------------------------------
    # 8. Save experiment configuration
    # --------------------------------------------------------

    experiment_config = {
        "experiment": "EXP-0010",
        "title": "Random Forest Molecular Baselines",
        "dataset": "ESOL / Delaney",
        "records": 1128,
        "target": "Measured log solubility",
        "split_seed": SEED,
        "split_counts": split_counts,
        "n_estimators": N_ESTIMATORS,
        "configurations": CONFIGURATIONS,
        "selection_metric": "Validation MAE",
        "test_set_used": False,
        "representations": [
            "Descriptors",
            "Morgan Fingerprints",
            "Combined"
        ]
    }

    with open(
        RESULTS_DIR / "experiment_config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            experiment_config,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # 9. Final report
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("EXP-0010 TRAINING COMPLETED")
    print("=" * 65)

    print("\nBEST VALIDATION RESULTS")
    print(summary_df.to_string(index=False))

    print("\nSaved files:")
    print("- results/validation_results.csv")
    print("- results/best_model_summary.csv")
    print("- results/experiment_config.json")
    print("- models/*.joblib")

    print("\nTEST SET REMAINS UNTOUCHED.")


if __name__ == "__main__":
    main()
