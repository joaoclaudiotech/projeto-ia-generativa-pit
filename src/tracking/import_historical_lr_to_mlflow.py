from __future__ import annotations

import json
import math
import os
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient


ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)

METRICS_DIR = ROOT / "reports" / "metrics" / "experiments"
COMPARISON_PATH = METRICS_DIR / "lr_comparison.json"
ARTIFACT_ROOT = ROOT / "mlruns" / "artifacts"
SUMMARY_PATH = ROOT / "reports" / "metrics" / "mlflow_import_summary.json"

EXPERIMENT_NAME = "MiniGPT - LR historicos preliminares"
TRACKING_URI = "sqlite:///mlflow.db"


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo nao encontrado: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def metric_value(value, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Metrica invalida: {name}={value}")
    return number


def main() -> None:
    comparison = read_json(COMPARISON_PATH)

    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI)

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

    if experiment is None:
        experiment_id = client.create_experiment(
            name=EXPERIMENT_NAME,
            artifact_location=ARTIFACT_ROOT.resolve().as_uri(),
        )
        experiment = client.get_experiment(experiment_id)

    experiment_id = experiment.experiment_id

    client.set_experiment_tag(
        experiment_id,
        "tracking_purpose",
        "historical_results_import",
    )
    client.set_experiment_tag(
        experiment_id,
        "comparison_status",
        "preliminary_not_fully_controlled",
    )

    constants = comparison["constant_hyperparameters"]
    imported_runs = []

    for ranking in comparison["ranking"]:
        name = ranking["experiment"]

        metrics_path = METRICS_DIR / f"transformer_{name}.json"
        result = read_json(metrics_path)

        if result["experiment"] != name:
            raise ValueError(f"Experimento divergente: {name}")

        checkpoint_relative = str(
            ranking["checkpoint"]
        ).replace("\\", "/")

        checkpoint_path = ROOT / checkpoint_relative

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint nao encontrado: {checkpoint_path}"
            )

        result_checkpoint = result["checkpoint_path"].replace("\\", "/")

        if result_checkpoint != checkpoint_relative:
            raise ValueError(f"Caminho do checkpoint divergente: {name}")

        expected_loss = float(ranking["best_validation_macro_loss"])
        recorded_loss = float(result["best_validation_macro_loss"])

        if abs(expected_loss - recorded_loss) > 1e-8:
            raise ValueError(f"Loss divergente: {name}")

        history = result["history"]

        if len(history) != int(result["epochs_completed"]):
            raise ValueError(f"Historico incompleto: {name}")

        existing = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=f"tags.source_experiment = '{name}'",
            max_results=1,
        )

        if existing:
            imported_runs.append({
                "experiment": name,
                "status": "already_imported",
                "run_id": existing[0].info.run_id,
            })
            print(f"JA IMPORTADO: {name}")
            continue

        architecture = result["architecture"]

        params = {
            "learning_rate": result["learning_rate"],
            "seed": result["seed"],
            "batch_size": result["batch_size"],
            "weight_decay": constants["weight_decay"],
            "gradient_clipping": constants["gradient_clipping"],
            "max_epochs": result["epochs_configured"],
            "epochs_completed": result["epochs_completed"],
            "patience": constants["patience"],
            "optimizer": "AdamW",
            "device": "CPU",
            "model_type": "ConditionalTransformer",
            "d_model": architecture["d_model"],
            "n_heads": architecture["n_heads"],
            "n_layers": architecture["n_layers"],
            "context_length": architecture["context_length"],
            "dropout": architecture["dropout"],
            "trainable_parameters": architecture["parameters"],
            "dataset_split": "validation",
            "selection_metric": "validation_macro_loss",
        }

        tags = {
            "source_experiment": name,
            "import_type": "historical_import",
            "training_reexecuted": "false",
            "comparison_status": "preliminary",
            "shared_train_loader_across_runs": "true",
            "shuffle_generator_reset_per_run": "false",
            "test_set_used_in_lr_experiment": "false",
            "best_epoch_was_last_epoch": str(
                result["best_epoch"] == result["epochs_completed"]
            ).lower(),
        }

        with mlflow.start_run(
            experiment_id=experiment_id,
            run_name=name,
            tags=tags,
        ) as active_run:

            mlflow.log_params(params)

            for epoch_data in history:
                step = int(epoch_data["epoch"])

                epoch_metrics = {
                    "train_balanced_loss": metric_value(
                        epoch_data["train_balanced_loss"],
                        "train_balanced_loss",
                    ),
                    "validation_macro_loss": metric_value(
                        epoch_data["validation_macro_loss"],
                        "validation_macro_loss",
                    ),
                    "validation_token_loss": metric_value(
                        epoch_data["validation_token_loss"],
                        "validation_token_loss",
                    ),
                    "epoch_duration_seconds": metric_value(
                        epoch_data["epoch_duration_seconds"],
                        "epoch_duration_seconds",
                    ),
                }

                for condition, value in epoch_data[
                    "validation_by_condition"
                ].items():
                    condition_name = (
                        condition.replace("|", "_").replace("-", "_")
                    )
                    metric_name = (
                        f"validation_condition_{condition_name}"
                    )
                    epoch_metrics[metric_name] = metric_value(
                        value,
                        metric_name,
                    )

                mlflow.log_metrics(epoch_metrics, step=step)

            mlflow.log_metrics({
                "best_validation_macro_loss": metric_value(
                    result["best_validation_macro_loss"],
                    "best_validation_macro_loss",
                ),
                "total_duration_seconds": metric_value(
                    result["total_duration_seconds"],
                    "total_duration_seconds",
                ),
            })

            artifacts = [
                (checkpoint_path, "checkpoints"),
                (metrics_path, "source_metrics"),
                (COMPARISON_PATH, "source_metrics"),
                (ROOT / "data" / "manifest.json", "data_context"),
                (
                    ROOT / "data" / "processed" / "tokenizer.json",
                    "data_context",
                ),
                (
                    ROOT / "reports" / "metrics" / "dataset_summary.json",
                    "data_context",
                ),
                (
                    ROOT / "src" / "training" / "experiment_lr.py",
                    "source_code",
                ),
                (ROOT / "requirements.txt", "reproducibility"),
                (Path(__file__), "source_code"),
            ]

            for artifact_path, destination in artifacts:
                if artifact_path.is_file():
                    mlflow.log_artifact(
                        str(artifact_path),
                        artifact_path=destination,
                    )

            run_id = active_run.info.run_id

        imported_runs.append({
            "experiment": name,
            "status": "imported",
            "run_id": run_id,
            "learning_rate": result["learning_rate"],
            "best_validation_macro_loss": (
                result["best_validation_macro_loss"]
            ),
            "best_epoch": result["best_epoch"],
            "checkpoint": checkpoint_relative,
        })

        print(f"IMPORTADO: {name} | run_id={run_id}")

    summary = {
        "experiment_name": EXPERIMENT_NAME,
        "tracking_uri": TRACKING_URI,
        "historical_import": True,
        "training_reexecuted": False,
        "comparison_is_fully_controlled": False,
        "limitations": [
            "O mesmo DataLoader de treino foi reutilizado entre as taxas.",
            "O gerador de embaralhamento nao foi reiniciado independentemente.",
            "Os tres experimentos terminaram na sexta epoca.",
            "A loss de validacao ainda melhorava na ultima epoca.",
            "A comparacao das taxas de aprendizado e preliminar.",
            "Os tres experimentos nao utilizaram o conjunto de teste.",
        ],
        "runs": imported_runs,
    }

    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=True, indent=4),
        encoding="utf-8",
    )

    print("\n===== IMPORTACAO CONCLUIDA =====")
    print("Experimento:", EXPERIMENT_NAME)
    print("Tracking URI:", mlflow.get_tracking_uri())
    print("Execucoes processadas:", len(imported_runs))
    print("Resumo:", SUMMARY_PATH)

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
