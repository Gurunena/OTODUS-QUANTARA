
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn import pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# EXP-0009: CLASSICAL MOLECULAR BASELINES
# Solubility Prediction
# ============================================================

SEED = 42
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0]

ROOT = Path(__file__).resolve().parents[3]

FEATURE_FILE = (
    ROOT / "experiments" /
    "EXP-0008-classical-molecular-baselines" /
    "results" / "molecular_features.npz"
)

METADATA_FILE = (
    ROOT / "experiments" /
    "EXP-0008-classical-molecular-baselines" /
    "results" / "feature_metadata.csv"
)

EXPERIMENT_DIR = (
    ROOT / "experiments" /
    "EXP-0009-classical-molecular-baselines"
)

RESULTS_DIR = EXPERIMENT_DIR / "results"
MODELS_DIR = EXPERIMENT_DIR / "models"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def calculate_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred)
    }


def main():

    print("=" * 65)
    print("OTODUS QUANTARA - EXP-0009")
    print("CLASSICAL MOLECULAR BASELINES")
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
    # 2. Data integrity checks
    # --------------------------------------------------------

    assert len(y) == 1128
    assert X_desc.shape == (1128, 32)
    assert X_fp.shape == (1128, 2048)
    assert X_combined.shape == (1128, 2080)

    assert np.isfinite(X_desc).all()
    assert np.isfinite(X_combined).all()
    assert np.isfinite(y).all()

    assert np.array_equal(
        X_combined,
        np.concatenate([X_desc, X_fp], axis=1)
    )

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
    # 3. Separate train and validation sets
    # --------------------------------------------------------

    train_mask = splits == "train"
    val_mask = splits == "validation"

    y_train = y[train_mask]
    y_val = y[val_mask]

    X_desc_train = X_desc[train_mask]
    X_desc_val = X_desc[val_mask]

    X_fp_train = X_fp[train_mask]
    X_fp_val = X_fp[val_mask]

    X_combined_train = X_combined[train_mask]
    X_combined_val = X_combined[val_mask]

    print("\nTraining records:", len(y_train))
    print("Validation records:", len(y_val))
    print("Test records: 113 (RESERVED)")

    # --------------------------------------------------------
    # 4. Mean baseline
    # --------------------------------------------------------

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(np.zeros((len(y_train), 1)), y_train)

    baseline_predictions = baseline.predict(
        np.zeros((len(y_val), 1))
    )

    baseline_metrics = calculate_metrics(
        y_val, baseline_predictions
    )

    results = [{
        "model": "Mean Baseline",
        "representation": "None",
        "alpha": None,
        **baseline_metrics
    }]

    print("\nMEAN BASELINE")
    print(baseline_metrics)

    # --------------------------------------------------------
    # 5. Define Ridge Regression models
    # --------------------------------------------------------

    descriptor_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge())
    ])

    fingerprint_pipeline = Pipeline([
        ("ridge", Ridge())
    ])

    combined_preprocessor = ColumnTransformer([
        ("descriptors", StandardScaler(), slice(0, 32)),
        ("fingerprints", "passthrough", slice(32, 2080))
    ])

    combined_pipeline = Pipeline([
        ("preprocessor", combined_preprocessor),
        ("ridge", Ridge())
    ])

    model_configs = [
        (
            "Descriptor Ridge",
            "Descriptors",
            descriptor_pipeline,
            X_desc_train,
            X_desc_val
        ),
        (
            "Fingerprint Ridge",
            "Morgan Fingerprints",
            fingerprint_pipeline,
            X_fp_train,
            X_fp_val
        ),
        (
            "Combined Ridge",
            "Descriptors + Fingerprints",
            combined_pipeline,
            X_combined_train,
            X_combined_val
        )
    ]

    # --------------------------------------------------------
    # 6. Validation-based alpha selection
    # --------------------------------------------------------

    best_models = {}

    for model_name, representation, pipeline, X_train, X_val in model_configs:

        print("\n" + "-" * 65)
        print(model_name.upper())
        print("-" * 65)

        best_mae = float("inf")
        best_model = None
        best_alpha = None

        for alpha in ALPHAS:

            pipeline.set_params(ridge__alpha=alpha)

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_val)

            metrics = calculate_metrics(y_val, predictions)

            results.append({
                "model": model_name,
                "representation": representation,
                "alpha": alpha,
                **metrics
            })

            print(
                f"Alpha: {alpha:<7} "
                f"MAE: {metrics['MAE']:.4f} "
                f"RMSE: {metrics['RMSE']:.4f} "
                f"R2: {metrics['R2']:.4f}"
            )

            if metrics["MAE"] < best_mae:
                best_mae = metrics["MAE"]
                best_alpha = alpha
                import copy
                best_model = copy.deepcopy(pipeline)

        best_predictions = best_model.predict(X_val)
        best_metrics = calculate_metrics(y_val, best_predictions)

        best_models[model_name] = {
          "model": best_model,
          "alpha": best_alpha,
               **best_metrics
        }

        model_filename = (
            model_name.lower().replace(" ", "_") + ".joblib"
        )

        joblib.dump(
            best_model,
            MODELS_DIR / model_filename
        )

        print("\nBest alpha:", best_alpha)
        print("Best validation MAE:", round(best_mae, 4))

    # --------------------------------------------------------
    # 7. Save validation results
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

    best_summary = pd.DataFrame([
     {
        "model": "Mean Baseline",
        "alpha": None,
        **baseline_metrics
     },
     *[
        {
            "model": name,
            "alpha": info["alpha"],
            "MAE": info["MAE"],
            "RMSE": info["RMSE"],
            "R2": info["R2"]
        }
        for name, info in best_models.items()
     ]
   ])

    best_summary.to_csv(
        RESULTS_DIR / "best_model_summary.csv",
        index=False
    )

    # --------------------------------------------------------
    # 8. Save experiment configuration
    # --------------------------------------------------------

    experiment_info = {
        "experiment": "EXP-0009",
        "title": "Classical Molecular Baselines - Solubility Prediction",
        "dataset": "ESOL / Delaney",
        "records": 1128,
        "target": "Measured log solubility",
        "split_seed": SEED,
        "split_counts": split_counts,
        "alpha_candidates": ALPHAS,
        "selection_metric": "Validation MAE",
        "test_set_used": False,
        "models": [
            "Mean Baseline",
            "Descriptor Ridge",
            "Fingerprint Ridge",
            "Combined Ridge"
        ]
    }

    with open(
        RESULTS_DIR / "experiment_config.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(experiment_info, file, indent=4)

    print("\n" + "=" * 65)
    print("EXP-0009 TRAINING COMPLETED")
    print("=" * 65)

    print("\nBEST VALIDATION RESULTS")
    print(best_summary.to_string(index=False))

    print("\nSaved files:")
    print("- results/validation_results.csv")
    print("- results/best_model_summary.csv")
    print("- results/experiment_config.json")
    print("- models/*.joblib")

    print("\nTEST SET REMAINS UNTOUCHED.")


if __name__ == "__main__":
    main()
