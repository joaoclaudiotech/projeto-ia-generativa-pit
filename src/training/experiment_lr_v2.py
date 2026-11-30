from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)

for directory in [
    ROOT / "src" / "data",
    ROOT / "src" / "models",
    ROOT / "src" / "training",
]:
    sys.path.insert(0, str(directory))

from dataset import (
    BATCH_SIZE,
    SEED as DATA_SEED,
    TRAIN_FILE,
    VALIDATION_FILE,
    NamesDataset,
    collate_batch,
)
from tokenizer import (
    CONDITION_TOKENS,
    PAD_TOKEN,
    TOKENIZER_FILE,
    NameTokenizer,
)
from transformer import ConditionalTransformer
from train_transformer import (
    calculate_sample_losses,
    build_condition_weights,
    evaluate,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
MAX_EPOCHS = 12
PATIENCE = 4

WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0

LEARNING_RATES = [1e-2, 1e-3, 1e-4]

DEVICE = torch.device("cpu")

MODEL_CONFIG = {
    "d_model": 32,
    "n_heads": 4,
    "n_layers": 2,
    "context_length": 32,
    "dropout": 0.1,
}

MODEL_DIR = ROOT / "models" / "experiments_v2"
METRICS_DIR = ROOT / "reports" / "metrics" / "experiments_v2"

COMPARISON_PATH = METRICS_DIR / "lr_comparison_v2.json"

PROTOCOL_VERSION = "v2_matched_initialization_and_batch_order"


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def model_state_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()

    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())

    return digest.hexdigest()


def learning_rate_tag(learning_rate: float) -> str:
    return (
        f"{learning_rate:.0e}"
        .replace("e-0", "e-")
        .replace("e+0", "e+")
    )


# ============================================================
# 3. TRAIN AND VALIDATION LOADERS ONLY
# ============================================================

def create_train_validation_loaders(
    tokenizer: NameTokenizer,
):
    if not TRAIN_FILE.is_file():
        raise FileNotFoundError(TRAIN_FILE)

    if not VALIDATION_FILE.is_file():
        raise FileNotFoundError(VALIDATION_FILE)

    train_dataset = NamesDataset(TRAIN_FILE, tokenizer)
    validation_dataset = NamesDataset(VALIDATION_FILE, tokenizer)

    pad_id = tokenizer.stoi[PAD_TOKEN]

    # Every experiment receives a new generator with the same seed.
    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
        collate_fn=partial(collate_batch, pad_id=pad_id),
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=partial(collate_batch, pad_id=pad_id),
    )

    return train_loader, validation_loader


def validate_reproducibility() -> None:
    print("\n===== CHECKING DATA ORDER =====")

    tokenizer = NameTokenizer.load(TOKENIZER_FILE)

    train_a, validation_a = create_train_validation_loaders(tokenizer)
    train_b, validation_b = create_train_validation_loaders(tokenizer)

    assert len(train_a) == len(train_b)
    assert len(validation_a) == len(validation_b)

    train_batches = 0
    train_samples = 0

    for batch_a, batch_b in zip(train_a, train_b, strict=True):
        xa, ya = batch_a
        xb, yb = batch_b

        assert torch.equal(xa, xb), (
            f"Different train inputs at batch {train_batches + 1}"
        )
        assert torch.equal(ya, yb), (
            f"Different train targets at batch {train_batches + 1}"
        )

        train_batches += 1
        train_samples += len(xa)

    validation_batches = 0

    for batch_a, batch_b in zip(
        validation_a,
        validation_b,
        strict=True,
    ):
        xa, ya = batch_a
        xb, yb = batch_b

        assert torch.equal(xa, xb)
        assert torch.equal(ya, yb)

        validation_batches += 1

    print("Train batches compared:", train_batches)
    print("Train samples compared:", train_samples)
    print("Validation batches compared:", validation_batches)
    print("Same train order: YES")
    print("Same validation data: YES")
    print("Test dataset instantiated: NO")

    del train_a, train_b, validation_a, validation_b, tokenizer
    gc.collect()


# ============================================================
# 4. JSON HELPERS AND EXISTING RESULTS
# ============================================================

def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    temporary_path.write_text(
        json.dumps(data, ensure_ascii=True, indent=4),
        encoding="utf-8",
    )

    os.replace(temporary_path, path)


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)

    return json.loads(path.read_text(encoding="utf-8"))


def load_completed_result(
    learning_rate: float,
    checkpoint_path: Path,
    metrics_path: Path,
):
    checkpoint_exists = checkpoint_path.is_file()
    metrics_exists = metrics_path.is_file()

    if checkpoint_exists != metrics_exists:
        raise RuntimeError(
            "Incomplete previous experiment. Check these files before "
            f"continuing: {checkpoint_path} and {metrics_path}"
        )

    if not checkpoint_exists:
        return None

    result = read_json(metrics_path)

    expected_name = f"lr_{learning_rate_tag(learning_rate)}_v2"

    if result.get("experiment") != expected_name:
        raise ValueError(f"Unexpected experiment in {metrics_path}")

    if result.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError(f"Unexpected protocol in {metrics_path}")

    if result.get("learning_rate") != learning_rate:
        raise ValueError(f"Unexpected learning rate in {metrics_path}")

    if not checkpoint_path.stat().st_size:
        raise ValueError(f"Empty checkpoint: {checkpoint_path}")

    print("REUSING COMPLETED RUN:", expected_name)
    return result


# ============================================================
# 5. TRAIN ONE LEARNING RATE
# ============================================================

def train_one_experiment(
    learning_rate: float,
    tokenizer: NameTokenizer,
    condition_weights: torch.Tensor,
    condition_token_ids: dict[int, str],
) -> dict:

    tag = learning_rate_tag(learning_rate)
    experiment_name = f"lr_{tag}_v2"

    checkpoint_path = (
        MODEL_DIR / f"transformer_lr_{tag}_v2.pt"
    )
    metrics_path = (
        METRICS_DIR / f"transformer_lr_{tag}_v2.json"
    )

    previous = load_completed_result(
        learning_rate,
        checkpoint_path,
        metrics_path,
    )

    if previous is not None:
        return previous

    print("\n" + "=" * 65)
    print("STARTING:", experiment_name)
    print("Learning rate:", learning_rate)
    print("Seed:", SEED)
    print("Maximum epochs:", MAX_EPOCHS)
    print("Patience:", PATIENCE)
    print("=" * 65)

    # Reset model initialization and random operations for each run.
    seed_everything(SEED)

    model = ConditionalTransformer(
        vocab_size=tokenizer.vocab_size,
        **MODEL_CONFIG,
    ).to(DEVICE)

    initial_weights_hash = model_state_sha256(model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY,
    )

    # New DataLoader and new shuffle generator for this learning rate.
    train_loader, validation_loader = (
        create_train_validation_loaders(tokenizer)
    )

    pad_id = tokenizer.stoi[PAD_TOKEN]

    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    stopped_early = False
    start_time = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.perf_counter()
        model.train()

        train_loss_sum = 0.0
        train_sample_count = 0

        for X, Y in train_loader:
            X = X.to(DEVICE)
            Y = Y.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            logits = model(X)

            sample_losses, _ = calculate_sample_losses(
                logits,
                Y,
                pad_id,
            )

            sample_weights = condition_weights[X[:, 1]]
            loss = (sample_losses * sample_weights).mean()

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite training loss: "
                    f"{experiment_name}, epoch {epoch}"
                )

            loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=GRAD_CLIP,
            )

            if not torch.isfinite(grad_norm):
                raise RuntimeError(
                    f"Non-finite gradient norm: "
                    f"{experiment_name}, epoch {epoch}"
                )

            optimizer.step()

            train_loss_sum += loss.item() * len(X)
            train_sample_count += len(X)

        if train_sample_count == 0:
            raise RuntimeError("No training samples were processed.")

        train_loss = train_loss_sum / train_sample_count

        validation_metrics = evaluate(
            model,
            validation_loader,
            pad_id,
            condition_token_ids,
            DEVICE,
        )

        validation_macro = float(
            validation_metrics["macro_loss"]
        )
        validation_token = float(
            validation_metrics["token_loss"]
        )

        if (
            not math.isfinite(validation_macro)
            or not math.isfinite(validation_token)
        ):
            raise RuntimeError(
                f"Non-finite validation metric: {experiment_name}"
            )

        epoch_duration = time.perf_counter() - epoch_start

        record = {
            "epoch": epoch,
            "train_balanced_loss": train_loss,
            "validation_macro_loss": validation_macro,
            "validation_token_loss": validation_token,
            "validation_by_condition": (
                validation_metrics["condition_losses"]
            ),
            "epoch_duration_seconds": round(epoch_duration, 2),
        }

        history.append(record)

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Train: {train_loss:.5f} | "
            f"Validation macro: {validation_macro:.5f} | "
            f"Validation token: {validation_token:.5f}"
        )

        if validation_macro < best_validation_loss:
            best_validation_loss = validation_macro
            best_epoch = epoch
            epochs_without_improvement = 0

            checkpoint = {
                "model_type": "conditional_transformer",
                "experiment": experiment_name,
                "learning_rate": learning_rate,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "vocab_size": tokenizer.vocab_size,
                "model_config": MODEL_CONFIG,
                "condition_token_ids": list(
                    condition_token_ids.keys()
                ),
                "seed": SEED,
                "data_order_seed": SEED,
                "initial_weights_sha256": initial_weights_hash,
                "best_validation_macro_loss": (
                    best_validation_loss
                ),
                "protocol_version": PROTOCOL_VERSION,
            }

            checkpoint_temp = checkpoint_path.with_suffix(
                checkpoint_path.suffix + ".tmp"
            )

            torch.save(checkpoint, checkpoint_temp)
            os.replace(checkpoint_temp, checkpoint_path)

            print("  Best validation checkpoint saved.")

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            stopped_early = True
            print(
                f"Early stopping after {PATIENCE} epochs "
                "without validation improvement."
            )
            break

    total_duration = time.perf_counter() - start_time

    if best_epoch == 0 or not checkpoint_path.is_file():
        raise RuntimeError(
            f"No valid best checkpoint created for {experiment_name}"
        )

    best_at_last_epoch = best_epoch == len(history)

    result = {
        "protocol_version": PROTOCOL_VERSION,
        "experiment": experiment_name,
        "learning_rate": learning_rate,
        "seed": SEED,
        "data_order_seed": SEED,
        "batch_size": BATCH_SIZE,
        "weight_decay": WEIGHT_DECAY,
        "gradient_clipping": GRAD_CLIP,
        "optimizer": "AdamW",
        "device": str(DEVICE),
        "epochs_configured": MAX_EPOCHS,
        "epochs_completed": len(history),
        "patience": PATIENCE,
        "best_epoch": best_epoch,
        "best_epoch_was_last_epoch": best_at_last_epoch,
        "stopped_early": stopped_early,
        "best_validation_macro_loss": best_validation_loss,
        "total_duration_seconds": round(total_duration, 2),
        "initial_weights_sha256": initial_weights_hash,
        "checkpoint_path": checkpoint_path.relative_to(ROOT).as_posix(),
        "architecture": {
            **MODEL_CONFIG,
            "parameters": sum(
                parameter.numel()
                for parameter in model.parameters()
            ),
        },
        "data_protocol": {
            "train_file": TRAIN_FILE.relative_to(ROOT).as_posix(),
            "validation_file": (
                VALIDATION_FILE.relative_to(ROOT).as_posix()
            ),
            "train_samples": len(train_loader.dataset),
            "validation_samples": len(validation_loader.dataset),
            "independent_train_loader": True,
            "same_batch_order_across_runs": True,
            "test_dataset_loaded": False,
            "test_metrics_computed": False,
        },
        "history": history,
    }

    write_json(metrics_path, result)

    print("\nCompleted:", experiment_name)
    print("Best epoch:", best_epoch)
    print("Best validation macro loss:", best_validation_loss)
    print("Duration (seconds):", round(total_duration, 2))
    print("Checkpoint:", checkpoint_path)

    return result


# ============================================================
# 6. COMPARISON REPORT
# ============================================================

def create_comparison_report(results: list[dict]) -> dict:
    if len(results) != len(LEARNING_RATES):
        raise RuntimeError("Not all learning rates have results.")

    hashes = {
        result["initial_weights_sha256"]
        for result in results
    }

    if len(hashes) != 1:
        raise RuntimeError(
            "Initial model weights differ between experiments."
        )

    ranking = sorted(
        results,
        key=lambda result: result["best_validation_macro_loss"],
    )

    ranking_items = []

    for index, result in enumerate(ranking, start=1):
        ranking_items.append({
            "rank": index,
            "experiment": result["experiment"],
            "learning_rate": result["learning_rate"],
            "best_epoch": result["best_epoch"],
            "epochs_completed": result["epochs_completed"],
            "best_validation_macro_loss": (
                result["best_validation_macro_loss"]
            ),
            "total_duration_seconds": (
                result["total_duration_seconds"]
            ),
            "checkpoint": result["checkpoint_path"],
            "best_epoch_was_last_epoch": (
                result["best_epoch_was_last_epoch"]
            ),
        })

    return {
        "title": "Matched Learning Rate Experiments - Version 2",
        "protocol_version": PROTOCOL_VERSION,
        "evaluation_criterion": (
            "Lowest validation_macro_loss. "
            "The test set is excluded from model selection."
        ),
        "controlled_hyperparameters": {
            "seed": SEED,
            "data_order_seed": SEED,
            "batch_size": BATCH_SIZE,
            "weight_decay": WEIGHT_DECAY,
            "gradient_clipping": GRAD_CLIP,
            "optimizer": "AdamW",
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "architecture": MODEL_CONFIG,
            "device": str(DEVICE),
        },
        "methodology": {
            "same_initial_weights": True,
            "same_train_batch_order": True,
            "independent_train_loader_per_run": True,
            "validation_loader_shuffle": False,
            "test_dataset_loaded": False,
            "test_metrics_computed": False,
            "single_seed_only": True,
        },
        "initial_weights_sha256": next(iter(hashes)),
        "ranking": ranking_items,
        "experiments_detail": {
            result["experiment"]: result
            for result in results
        },
    }


# ============================================================
# 7. MAIN
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Controlled learning-rate experiments v2."
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate data order and paths without training.",
    )
    args = parser.parse_args()

    if DATA_SEED != SEED:
        raise ValueError(
            f"Dataset seed ({DATA_SEED}) differs from experiment seed ({SEED})."
        )

    validate_reproducibility()

    if args.check_only:
        print("\nCHECK ONLY FINISHED. NO TRAINING WAS EXECUTED.")
        return

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer = NameTokenizer.load(TOKENIZER_FILE)

    condition_weights = build_condition_weights(
        tokenizer,
        DEVICE,
    )

    condition_token_ids = {
        tokenizer.stoi[token]: f"{theme}|{profile}"
        for (theme, profile), token in CONDITION_TOKENS.items()
    }

    results = []

    for learning_rate in LEARNING_RATES:
        result = train_one_experiment(
            learning_rate=learning_rate,
            tokenizer=tokenizer,
            condition_weights=condition_weights,
            condition_token_ids=condition_token_ids,
        )
        results.append(result)

    comparison = create_comparison_report(results)
    write_json(COMPARISON_PATH, comparison)

    print("\n===== VERSION 2 FINAL RANKING =====")

    for item in comparison["ranking"]:
        print(
            f"Rank {item['rank']}: {item['experiment']} | "
            f"LR={item['learning_rate']} | "
            f"Validation macro={item['best_validation_macro_loss']:.6f} | "
            f"Epoch={item['best_epoch']}/{item['epochs_completed']}"
        )

    print("\nComparison report:", COMPARISON_PATH)
    print("Initial weights identical: YES")
    print("Test dataset loaded: NO")


if __name__ == "__main__":
    main()
