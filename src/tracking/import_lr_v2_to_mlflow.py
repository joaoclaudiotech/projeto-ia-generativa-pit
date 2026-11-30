from __future__ import annotations

import json
import math
import os
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient


ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)

METRICS_DIR = ROOT / "reports" / "metrics" / "experiments_v2"
MODEL_DIR = ROOT / "models" / "experiments_v2"

COMPARISON_PATH = METRICS_DIR / "lr_comparison_v2.json"
SUMMARY_PATH = (
    ROOT / "reports" / "metrics" / "mlflow_import_summary_v2.json"
)

ARTIFACT_ROOT = ROOT / "mlruns" / "artifacts"
TRACKING_URI = "sqlite:///mlflow.db"

EXPERIMENT_NAME = "MiniGPT - Learning Rates Controlados v2"

EXPECTED_RUNS = [
    "lr_1e-3_v2",
    "lr_1e-2_v2",
    "lr_1e-4_v2",
]


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def finite_metric(value, name: str) -> float:
    number = float(value)

    if not math.isfinite(number):
        raise ValueError(f"Invalid metric {name}: {value}")

    return number


def collect_artifacts(
    result: dict,
    comparison: dict,
    experiment_id: str,
    client: MlflowClient,
) -> list[dict]:

    imported = []

    for ranking in comparison["ranking"]:
        name = ranking["experiment"]

        if name not in EXPECTED_RUNS:
            raise ValueError(f"Unexpected experiment: {name}")

        metrics_path = METRICS_DIR / f"transformer_{name}.json"
        metrics = read_json(metrics_path)

        checkpoint_path = ROOT / metrics["checkpoint_path"]

        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)

        if len(metrics["history"]) != 12:
            raise ValueError(f"Expected 12 epochs for {name}")

        if metrics["data_protocol"]["test_dataset_loaded"]:
            raise ValueError(f"Test dataset was loaded in {name}")

        if metrics["data_protocol"]["test_metrics_computed"]:
            raise ValueError(f"Test metrics were computed in {name}")

        if metrics["initial_weights_sha256"] != (
            comparison["initial_weights_sha256"]
        ):
            raise ValueError(f"Initial weights mismatch in {name}")

        if abs(
            float(ranking["best_validation_macro_loss"])
            - float(metrics["best_validation_macro_loss"])
        ) > 1e-8:
            raise ValueError(f"Validation loss mismatch in {name}")

        existing = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=f"tags.source_experiment = '{name}'",
            max_results=1,
        )

        if existing:
            imported.append({
                "experiment": name,
                "status": "already_imported",
                "run_id": existing[0].info.run_id,
            })
            print("ALREADY IMPORTED:", name)
            continue

        architecture = metrics["architecture"]

        params = {
            "learning_rate": metrics["learning_rate"],
            "seed": metrics["seed"],
            "data_order_seed": metrics["data_order_seed"],
            "batch_size": metrics["batch_size"],
            "weight_decay": metrics["weight_decay"],
            "gradient_clipping": metrics["gradient_clipping"],
            "optimizer": metrics["optimizer"],
            "device": metrics["device"],
            "max_epochs": metrics["epochs_configured"],
            "epochs_completed": metrics["epochs_completed"],
            "patience": metrics["patience"],
            "d_model": architecture["d_model"],
            "n_heads": architecture["n_heads"],
            "n_layers": architecture["n_layers"],
            "context_length": architecture["context_length"],
            "dropout": architecture["dropout"],
            "trainable_parameters": architecture["parameters"],
            "selection_metric": "validation_macro_loss",
            "protocol_version": metrics["protocol_version"],
        }

        tags = {
            "source_experiment": name,
            "protocol_version": metrics["protocol_version"],
            "import_type": "historical_training_import",
            "training_reexecuted": "false",
            "comparison_status": "matched_single_seed",
            "same_initial_weights": "true",
            "same_train_batch_order": "true",
            "independent_train_loader": "true",
            "test_set_used": "false",
            "single_seed_only": "true",
            "best_epoch_was_last_epoch": str(
                metrics["best_epoch_was_last_epoch"]
            ).lower(),
        }

        with mlflow.start_run(
            experiment_id=experiment_id,
            run_name=name,
            tags=tags,
        ) as active_run:

            mlflow.log_params(params)

            for epoch_data in metrics["history"]:
                step = int(epoch_data["epoch"])

                epoch_metrics = {
                    "train_balanced_loss": finite_metric(
                        epoch_data["train_balanced_loss"],
                        "train_balanced_loss",
                    ),
                    "validation_macro_loss": finite_metric(
                        epoch_data["validation_macro_loss"],
                        "validation_macro_loss",
                    ),
                    "validation_token_loss": finite_metric(
                        epoch_data["validation_token_loss"],
                        "validation_token_loss",
                    ),
                    "epoch_duration_seconds": finite_metric(
                        epoch_data["epoch_duration_seconds"],
                        "epoch_duration_seconds",
                    ),
                }

                for condition, value in (
                    epoch_data["validation_by_condition"].items()
                ):
                    metric_name = (
                        "validation_condition_"
                        + condition.replace("|", "_").replace("-", "_")
                    )

                    epoch_metrics[metric_name] = finite_metric(
                        value,
                        metric_name,
                    )

                mlflow.log_metrics(epoch_metrics, step=step)

            mlflow.log_metrics({
                "best_validation_macro_loss": finite_metric(
                    metrics["best_validation_macro_loss"],
                    "best_validation_macro_loss",
                ),
                "best_epoch": metrics["best_epoch"],
                "total_duration_seconds": finite_metric(
                    metrics["total_duration_seconds"],
                    "total_duration_seconds",
                ),
            })

            artifacts = [
                (checkpoint_path, "checkpoints"),
                (metrics_path, "source_metrics"),
                (COMPARISON_PATH, "source_metrics"),
                (
                    ROOT / "data" / "manifest.json",
                    "data_context",
                ),
                (
                    ROOT / "data" / "processed" / "tokenizer.json",
                    "data_context",
                ),
                (
                    ROOT / "reports" / "metrics" / "dataset_summary.json",
                    "data_context",
                ),
                (
                    ROOT / "src" / "training" / "experiment_lr_v2.py",
                    "source_code",
                ),
                (Path(__file__), "source_code"),
                (ROOT / "requirements.txt", "reproducibility"),
            ]

            for artifact_path, destination in artifacts:
                if artifact_path.is_file():
                    mlflow.log_artifact(
                        str(artifact_path),
                        artifact_path=destination,
                    )

            run_id = active_run.info.run_id

        imported.append({
            "experiment": name,
            "status": "imported",
            "run_id": run_id,
            "learning_rate": metrics["learning_rate"],
            "best_validation_macro_loss": (
                metrics["best_validation_macro_loss"]
            ),
            "best_epoch": metrics["best_epoch"],
            "checkpoint": metrics["checkpoint_path"],
        })

        print("IMPORTED:", name, "| run_id:", run_id)

    return imported


def main() -> None:
    comparison = read_json(COMPARISON_PATH)

    actual_names = {
        item["experiment"] for item in comparison["ranking"]
    }

    if actual_names != set(EXPECTED_RUNS):
        raise ValueError("The three expected experiments were not found.")

    initial_hashes = {
        metrics["initial_weights_sha256"]
        for metrics in comparison["experiments_detail"].values()
    }

    if len(initial_hashes) != 1:
        raise ValueError("Initial model weights are not identical.")

    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI)

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

    if experiment is None:
        experiment_id = client.create_experiment(
            name=EXPERIMENT_NAME,
            artifact_location=ARTIFACT_ROOT.resolve().as_uri(),
        )
    else:
        experiment_id = experiment.experiment_id

    client.set_experiment_tag(
        experiment_id,
        "purpose",
        "matched_learning_rate_comparison",
    )
    client.set_experiment_tag(
        experiment_id,
        "protocol_version",
        "v2",
    )

    imported_runs = collect_artifacts(
        {},
        comparison,
        experiment_id,
        client,
    )

    summary = {
        "experiment_name": EXPERIMENT_NAME,
        "tracking_uri": TRACKING_URI,
        "historical_import": True,
        "training_reexecuted": False,
        "protocol_version": "v2",
        "same_initial_weights": True,
        "same_train_batch_order": True,
        "test_dataset_loaded": False,
        "test_metrics_computed": False,
        "single_seed_only": True,
        "limitations": [
            "The experiments used only one random seed.",
            "The learning rate 1e-4 reached its best validation loss at epoch 12.",
            "The experiments reached the configured maximum of 12 epochs.",
            "The results are controlled for initialization and batch order, but do not measure variability across random seeds.",
        ],
        "runs": imported_runs,
    }

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=True, indent=4),
        encoding="utf-8",
    )

    print("\n===== MLFLOW V2 IMPORT FINISHED =====")
    print("Experiment:", EXPERIMENT_NAME)
    print("Tracking URI:", mlflow.get_tracking_uri())
    print("Runs processed:", len(imported_runs))
    print("Summary:", SUMMARY_PATH)

    for item in imported_runs:
        print(
            item["experiment"],
            "|",
            item["status"],
            "|",
            item.get("run_id", ""),
        )


if __name__ == "__main__":
    main()
