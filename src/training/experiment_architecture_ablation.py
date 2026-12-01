from __future__ import annotations

import argparse
import gc
import hashlib
import json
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

SEED = 42
MAX_EPOCHS = 12
PATIENCE = 4
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
DEVICE = torch.device("cpu")

EXPERIMENTS = [
    {
        "name": "larger_transformer",
        "config": {
            "d_model": 48,
            "n_heads": 4,
            "n_layers": 3,
            "context_length": 32,
            "dropout": 0.1,
        },
        "ablation": False,
    },
    {
        "name": "no_condition_ablation",
        "config": {
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 2,
            "context_length": 32,
            "dropout": 0.1,
        },
        "ablation": True,
    },
]

OUTPUT_DIR = ROOT / "models" / "experiments_comparison"
METRICS_DIR = ROOT / "reports" / "metrics" / "experiments_comparison"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def state_hash(model) -> str:
    digest = hashlib.sha256()

    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())

    return digest.hexdigest()


def make_loaders(tokenizer):
    train_dataset = NamesDataset(TRAIN_FILE, tokenizer)
    validation_dataset = NamesDataset(VALIDATION_FILE, tokenizer)

    pad_id = tokenizer.stoi[PAD_TOKEN]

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


@torch.no_grad()
def evaluate_ablation(
    model,
    loader,
    pad_id,
    condition_token_ids,
    device,
    fixed_condition_id,
):
    model.eval()

    total_token_loss = 0.0
    total_tokens = 0
    condition_loss_sum = {key: 0.0 for key in condition_token_ids}
    condition_counts = {key: 0 for key in condition_token_ids}

    for X, Y in loader:
        X = X.to(device)
        Y = Y.to(device)

        # Preserva a categoria verdadeira apenas para avaliar.
        original_condition_ids = X[:, 1].clone()

        # O modelo recebe exatamente a mesma condição em todos os casos.
        X[:, 1] = fixed_condition_id

        logits = model(X)
        sample_losses, token_losses = calculate_sample_losses(
            logits, Y, pad_id
        )

        valid_tokens = Y.ne(pad_id)
        total_token_loss += token_losses.sum().item()
        total_tokens += valid_tokens.sum().item()

        for token_id in condition_token_ids:
            selected = original_condition_ids.eq(token_id)

            if selected.any():
                condition_loss_sum[token_id] += (
                    sample_losses[selected].sum().item()
                )
                condition_counts[token_id] += selected.sum().item()

    condition_losses = {}

    for token_id, label in condition_token_ids.items():
        count = condition_counts[token_id]

        if count == 0:
            raise ValueError(f"Categoria sem exemplos: {label}")

        condition_losses[label] = condition_loss_sum[token_id] / count

    return {
        "token_loss": total_token_loss / total_tokens,
        "macro_loss": sum(condition_losses.values()) / len(condition_losses),
        "condition_losses": condition_losses,
    }


def train_experiment(spec, tokenizer, condition_weights, condition_token_ids):
    name = spec["name"]
    config = spec["config"]
    ablation = spec["ablation"]

    checkpoint_path = OUTPUT_DIR / f"{name}.pt"
    metrics_path = METRICS_DIR / f"{name}.json"

    if checkpoint_path.exists() or metrics_path.exists():
        raise FileExistsError(
            f"Resultado existente: {name}. "
            "Verifique os arquivos antes de executar novamente."
        )

    print("\n" + "=" * 65)
    print("EXPERIMENTO:", name)
    print("Arquitetura:", config)
    print("Ablação:", ablation)
    print("=" * 65)

    seed_everything(SEED)

    model = ConditionalTransformer(
        vocab_size=tokenizer.vocab_size,
        **config,
    ).to(DEVICE)

    initial_hash = state_hash(model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    train_loader, validation_loader = make_loaders(tokenizer)
    pad_id = tokenizer.stoi[PAD_TOKEN]

    fixed_condition_id = next(iter(condition_token_ids))

    best_loss = float("inf")
    best_epoch = 0
    patience_count = 0
    history = []
    start_time = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.perf_counter()
        model.train()

        loss_sum = 0.0
        sample_count = 0

        for X, Y in train_loader:
            X = X.to(DEVICE)
            Y = Y.to(DEVICE)

            # Guarda a categoria verdadeira antes da ablação.
            original_condition_ids = X[:, 1].clone()

            if ablation:
                X[:, 1] = fixed_condition_id

            optimizer.zero_grad(set_to_none=True)

            logits = model(X)
            sample_losses, _ = calculate_sample_losses(
                logits, Y, pad_id
            )

            # Os pesos continuam usando a categoria verdadeira.
            sample_weights = condition_weights[original_condition_ids]
            loss = (sample_losses * sample_weights).mean()

            if not torch.isfinite(loss):
                raise RuntimeError("Loss não finita.")

            loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), GRAD_CLIP
            )

            if not torch.isfinite(grad_norm):
                raise RuntimeError("Gradiente não finito.")

            optimizer.step()

            loss_sum += loss.item() * len(X)
            sample_count += len(X)

        if ablation:
            validation = evaluate_ablation(
                model,
                validation_loader,
                pad_id,
                condition_token_ids,
                DEVICE,
                fixed_condition_id,
            )
        else:
            validation = evaluate(
                model,
                validation_loader,
                pad_id,
                condition_token_ids,
                DEVICE,
            )

        validation_macro = float(validation["macro_loss"])
        validation_token = float(validation["token_loss"])

        if not np.isfinite(validation_macro):
            raise RuntimeError("Métrica de validação não finita.")

        record = {
            "epoch": epoch,
            "train_balanced_loss": loss_sum / sample_count,
            "validation_macro_loss": validation_macro,
            "validation_token_loss": validation_token,
            "validation_by_condition": validation["condition_losses"],
            "duration_seconds": round(time.perf_counter() - epoch_start, 2),
        }
        history.append(record)

        print(
            f"Época {epoch:02d}/{MAX_EPOCHS} | "
            f"Treino: {record['train_balanced_loss']:.5f} | "
            f"Validação macro: {validation_macro:.5f}"
        )

        if validation_macro < best_loss:
            best_loss = validation_macro
            best_epoch = epoch
            patience_count = 0

            checkpoint = {
                "model_type": "conditional_transformer",
                "experiment": name,
                "model_state_dict": model.state_dict(),
                "model_config": config,
                "vocab_size": tokenizer.vocab_size,
                "epoch": epoch,
                "learning_rate": LEARNING_RATE,
                "seed": SEED,
                "initial_weights_sha256": initial_hash,
                "best_validation_macro_loss": best_loss,
                "ablation": ablation,
                "fixed_condition_token_id": (
                    fixed_condition_id if ablation else None
                ),
            }

            temporary = checkpoint_path.with_suffix(".pt.tmp")
            torch.save(checkpoint, temporary)
            os.replace(temporary, checkpoint_path)

        else:
            patience_count += 1

        if patience_count >= PATIENCE:
            print("Early stopping.")
            break

    duration = time.perf_counter() - start_time

    result = {
        "experiment": name,
        "ablation": ablation,
        "architecture": {
            **config,
            "parameters": sum(p.numel() for p in model.parameters()),
        },
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "epochs_configured": MAX_EPOCHS,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_macro_loss": best_loss,
        "duration_seconds": round(duration, 2),
        "initial_weights_sha256": initial_hash,
        "checkpoint": checkpoint_path.relative_to(ROOT).as_posix(),
        "data_protocol": {
            "train_samples": len(train_loader.dataset),
            "validation_samples": len(validation_loader.dataset),
            "test_dataset_loaded": False,
            "test_metrics_computed": False,
        },
        "history": history,
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(result, indent=4, ensure_ascii=True),
        encoding="utf-8",
    )

    print("\nConcluído:", name)
    print("Melhor época:", best_epoch)
    print("Melhor validação:", best_loss)
    print("Duração:", round(duration, 2), "segundos")
    print("Checkpoint:", checkpoint_path)

    del model, optimizer, train_loader, validation_loader
    gc.collect()

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verifica dados e configurações sem treinar.",
    )
    args = parser.parse_args()

    if DATA_SEED != SEED:
        raise ValueError("A seed do dataset não corresponde à seed experimental.")

    tokenizer = NameTokenizer.load(TOKENIZER_FILE)

    train_loader, validation_loader = make_loaders(tokenizer)

    print("Amostras de treino:", len(train_loader.dataset))
    print("Amostras de validação:", len(validation_loader.dataset))
    print("Lotes de treino:", len(train_loader))
    print("Lotes de validação:", len(validation_loader))
    print("Conjunto de teste carregado: NÃO")

    condition_weights = build_condition_weights(tokenizer, DEVICE)

    condition_token_ids = {
        tokenizer.stoi[token]: f"{theme}|{profile}"
        for (theme, profile), token in CONDITION_TOKENS.items()
    }

    if args.check_only:
        print("\nCHECK ONLY concluído. Nenhum treinamento executado.")
        return

    del train_loader, validation_loader
    gc.collect()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for spec in EXPERIMENTS:
        results.append(
            train_experiment(
                spec,
                tokenizer,
                condition_weights,
                condition_token_ids,
            )
        )

    summary = {
        "title": "Architecture and Conditioning Ablation Experiments",
        "protocol": {
            "seed": SEED,
            "learning_rate": LEARNING_RATE,
            "optimizer": "AdamW",
            "test_dataset_loaded": False,
            "test_metrics_computed": False,
        },
        "results": results,
    }

    summary_path = METRICS_DIR / "comparison_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=4, ensure_ascii=True),
        encoding="utf-8",
    )

    print("\nResumo salvo em:", summary_path)


if __name__ == "__main__":
    main()
