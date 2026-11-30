from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

# ============================================================
# 1. CAMINHOS E IMPORTACOES
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT_DIR / "src" / "data"))
sys.path.insert(0, str(ROOT_DIR / "src" / "models"))

from dataset import create_dataloaders
from tokenizer import CONDITION_TOKENS, PAD_TOKEN
from bigram import ConditionalBigramLanguageModel


TRAIN_FILE = ROOT_DIR / "data" / "curated" / "names_train.parquet"

MODEL_DIR = ROOT_DIR / "models"
METRICS_DIR = ROOT_DIR / "reports" / "metrics"

MODEL_FILE = MODEL_DIR / "bigram_best.pt"
METRICS_FILE = METRICS_DIR / "bigram_training.json"


# ============================================================
# 2. HIPERPARAMETROS
# ============================================================

SEED = 42
EPOCHS = 12
LEARNING_RATE = 0.01
WEIGHT_DECAY = 0.0001
PATIENCE = 3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 3. FUNCAO DE PERDA POR EXEMPLO
# ============================================================

def calculate_sample_losses(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Calcula a perda média de cada nome.

    Os tokens PAD não participam da perda.
    """

    batch_size, sequence_length, vocab_size = logits.shape

    token_losses = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        targets.reshape(-1),
        ignore_index=pad_id,
        reduction="none",
    ).view(batch_size, sequence_length)

    valid_mask = targets.ne(pad_id)

    valid_counts = valid_mask.sum(dim=1).clamp_min(1)

    sample_losses = (
        token_losses.sum(dim=1) / valid_counts
    )

    return sample_losses, token_losses


# ============================================================
# 4. PESOS PARA EQUILIBRAR AS CATEGORIAS
# ============================================================

def build_condition_weights(
    tokenizer,
    device: torch.device,
) -> torch.Tensor:

    train_df = pd.read_parquet(TRAIN_FILE)

    counts = train_df.groupby(
        ["theme", "profile"]
    ).size()

    total = len(train_df)
    number_of_conditions = len(CONDITION_TOKENS)

    weights = torch.zeros(
        tokenizer.vocab_size,
        dtype=torch.float32,
    )

    print("\n===== PESOS DAS CATEGORIAS =====")

    for condition, token in CONDITION_TOKENS.items():

        count = int(counts.loc[condition])

        # Cada categoria recebe aproximadamente o mesmo
        # peso total, independentemente da quantidade de dados.
        weight = total / (
            number_of_conditions * count
        )

        token_id = tokenizer.stoi[token]

        weights[token_id] = weight

        print(
            f"{condition[0]} | {condition[1]}: "
            f"{count} exemplos | peso {weight:.4f}"
        )

    return weights.to(device)


# ============================================================
# 5. AVALIACAO
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    loader,
    pad_id: int,
    condition_token_ids: list[int],
    device: torch.device,
) -> dict:

    model.eval()

    total_token_loss = 0.0
    total_tokens = 0

    condition_loss_sum = defaultdict(float)
    condition_sample_count = defaultdict(int)

    for X, Y in loader:

        X = X.to(device)
        Y = Y.to(device)

        logits = model(X)

        sample_losses, token_losses = calculate_sample_losses(
            logits,
            Y,
            pad_id,
        )

        valid_tokens = Y.ne(pad_id)

        total_token_loss += token_losses.sum().item()
        total_tokens += valid_tokens.sum().item()

        condition_ids = X[:, 1]

        for token_id in condition_token_ids:

            selected = condition_ids.eq(token_id)

            if selected.any():

                condition_loss_sum[token_id] += (
                    sample_losses[selected].sum().item()
                )

                condition_sample_count[token_id] += (
                    selected.sum().item()
                )

    condition_losses = {}

    for token_id in condition_token_ids:

        count = condition_sample_count[token_id]

        if count == 0:
            raise ValueError(
                f"Condição sem exemplos na avaliação: {token_id}"
            )

        condition_name = model.condition_lookup[token_id].item()

        condition_losses[str(condition_name)] = (
            condition_loss_sum[token_id] / count
        )

    macro_loss = sum(
        condition_losses.values()
    ) / len(condition_losses)

    return {
        "token_loss": total_token_loss / total_tokens,
        "macro_loss": macro_loss,
        "condition_losses": condition_losses,
    }


# ============================================================
# 6. TREINAMENTO
# ============================================================

def main() -> None:

    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("GERADOR CONDICIONAL DE NOMES")
    print("TREINAMENTO DO BASELINE DE BIGRAMAS")
    print("=" * 60)

    print("\nDispositivo:", DEVICE)

    train_loader, validation_loader, test_loader, tokenizer = (
        create_dataloaders()
    )

    pad_id = tokenizer.stoi[PAD_TOKEN]

    condition_token_ids = [
        tokenizer.stoi[token]
        for token in CONDITION_TOKENS.values()
    ]

    model = ConditionalBigramLanguageModel(
        vocab_size=tokenizer.vocab_size,
        condition_token_ids=condition_token_ids,
    ).to(DEVICE)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("\nParâmetros do modelo:", parameter_count)
    print("Batches por época:", len(train_loader))

    condition_weights = build_condition_weights(
        tokenizer,
        DEVICE,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    history = []

    print("\n===== INICIANDO TREINAMENTO =====")

    for epoch in range(1, EPOCHS + 1):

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

            # X[:, 1] contém o token da condição.
            sample_weights = condition_weights[X[:, 1]]

            loss = (
                sample_losses * sample_weights
            ).mean()

            if not torch.isfinite(loss):
                raise RuntimeError("Loss não finita.")

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            train_loss_sum += loss.item() * len(X)
            train_sample_count += len(X)

        train_loss = (
            train_loss_sum / train_sample_count
        )

        validation_metrics = evaluate(
            model,
            validation_loader,
            pad_id,
            condition_token_ids,
            DEVICE,
        )

        validation_loss = validation_metrics["macro_loss"]

        print(
            f"Época {epoch:02d}/{EPOCHS} | "
            f"Treino equilibrado: {train_loss:.4f} | "
            f"Validação macro: {validation_loss:.4f} | "
            f"Validação por token: "
            f"{validation_metrics['token_loss']:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train_balanced_loss": train_loss,
            "validation_macro_loss": validation_loss,
            "validation_token_loss": validation_metrics["token_loss"],
            "validation_by_condition": (
                validation_metrics["condition_losses"]
            ),
        })

        # Early stopping baseado na loss macro da validação.
        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_type": "conditional_bigram",
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "vocab_size": tokenizer.vocab_size,
                    "condition_token_ids": condition_token_ids,
                    "seed": SEED,
                    "context_length": 32,
                },
                MODEL_FILE,
            )

            print("  Melhor modelo salvo.")

        else:

            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping acionado.")

            break

    # ========================================================
    # 7. TESTE DO MELHOR MODELO
    # ========================================================

    print("\n===== AVALIAÇÃO DO MELHOR MODELO =====")

    checkpoint = torch.load(
        MODEL_FILE,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    test_metrics = evaluate(
        model,
        test_loader,
        pad_id,
        condition_token_ids,
        DEVICE,
    )

    print("Melhor época:", best_epoch)

    print(
        "Loss macro no teste:",
        f"{test_metrics['macro_loss']:.4f}"
    )

    print(
        "Loss por token no teste:",
        f"{test_metrics['token_loss']:.4f}"
    )

    print("\nLoss por condição:")

    for condition, loss in test_metrics["condition_losses"].items():

        print(f"Condição {condition}: {loss:.4f}")

    # ========================================================
    # 8. SALVAMENTO DAS METRICAS
    # ========================================================

    results = {
        "model": "conditional_bigram",
        "seed": SEED,
        "device": str(DEVICE),
        "vocab_size": tokenizer.vocab_size,
        "parameters": parameter_count,
        "batch_size": 128,
        "learning_rate": LEARNING_RATE,
        "epochs_configured": EPOCHS,
        "best_epoch": best_epoch,
        "best_validation_macro_loss": best_validation_loss,
        "test_metrics": test_metrics,
        "history": history,
    }

    with open(
        METRICS_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print("\n===== ARQUIVOS SALVOS =====")
    print(MODEL_FILE)
    print(METRICS_FILE)

    print("\nTreinamento do baseline concluído!")


if __name__ == "__main__":
    main()
