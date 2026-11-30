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
from tokenizer import CONDITION_TOKENS, PAD_TOKEN, BOS_TOKEN, EOS_TOKEN
from transformer import ConditionalTransformer, generate


TRAIN_FILE = ROOT_DIR / "data" / "curated" / "names_train.parquet"

MODEL_DIR = ROOT_DIR / "models"
METRICS_DIR = ROOT_DIR / "reports" / "metrics"

MODEL_FILE = MODEL_DIR / "transformer_best.pt"
METRICS_FILE = METRICS_DIR / "transformer_training.json"


# ============================================================
# 2. HIPERPARAMETROS
# ============================================================

SEED = 42
EPOCHS = 12
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01
PATIENCE = 4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 3. CALCULO DA LOSS POR EXEMPLO
# ============================================================

def calculate_sample_losses(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Calcula a loss de cada nome.

    PAD nao participa da funcao de perda.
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
# 4. EQUILIBRIO ENTRE AS CATEGORIAS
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
    condition_token_ids: dict[int, str],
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

        for token_id, label in condition_token_ids.items():

            selected = condition_ids.eq(token_id)

            if selected.any():

                condition_loss_sum[label] += (
                    sample_losses[selected].sum().item()
                )

                condition_sample_count[label] += (
                    selected.sum().item()
                )

    condition_losses = {}

    for _, label in condition_token_ids.items():

        count = condition_sample_count[label]

        if count == 0:
            raise ValueError(
                f"Condicao sem exemplos: {label}"
            )

        condition_losses[label] = (
            condition_loss_sum[label] / count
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
# 6. GERACAO DE NOMES
# ============================================================

@torch.no_grad()
def generate_examples(
    model,
    tokenizer,
    device: torch.device,
) -> dict:

    model.eval()

    eos_id = tokenizer.stoi[EOS_TOKEN]
    bos_id = tokenizer.stoi[BOS_TOKEN]

    character_ids = [
        tokenizer.stoi[character]
        for character in sorted(tokenizer.char_tokens)
    ]

    allowed_ids = character_ids + [eos_id]

    results = {}

    print("\n===== AMOSTRAS GERADAS =====")

    for (theme, profile), condition_token in CONDITION_TOKENS.items():

        condition_id = tokenizer.stoi[condition_token]

        prompt = torch.tensor(
            [[bos_id, condition_id]],
            dtype=torch.long,
            device=device,
        )

        label = f"{theme}|{profile}"

        generated_names = []

        for _ in range(3):

            generated = generate(
                model=model,
                prompt=prompt,
                allowed_token_ids=allowed_ids,
                eos_id=eos_id,
                max_new_tokens=21,
                temperature=0.8,
                top_k=8,
            )

            name = tokenizer.decode(
                generated[0].tolist()
            )

            generated_names.append(name)

        results[label] = generated_names

        print(f"\n{label}:")

        for name in generated_names:
            print(" -", repr(name))

    return results


# ============================================================
# 7. TREINAMENTO PRINCIPAL
# ============================================================

def main() -> None:

    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("GERADOR CONDICIONAL DE NOMES")
    print("TREINAMENTO DO TRANSFORMER")
    print("=" * 60)

    print("\nDispositivo:", DEVICE)

    (
        train_loader,
        validation_loader,
        test_loader,
        tokenizer,
    ) = create_dataloaders()

    pad_id = tokenizer.stoi[PAD_TOKEN]

    condition_token_ids = {
        tokenizer.stoi[token]: (
            f"{theme}|{profile}"
        )
        for (theme, profile), token in CONDITION_TOKENS.items()
    }

    # Construcao da arquitetura.
    model = ConditionalTransformer(
        vocab_size=tokenizer.vocab_size,
    ).to(DEVICE)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("\n===== CONFIGURACAO =====")

    print("Vocabulario:", tokenizer.vocab_size)
    print("Parametros:", parameter_count)
    print("Batches por epoca:", len(train_loader))
    print("Learning rate:", LEARNING_RATE)
    print("Epocas maximas:", EPOCHS)

    assert parameter_count == 28836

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

            # A segunda posicao da entrada identifica a condicao.
            sample_weights = condition_weights[X[:, 1]]

            # Media equilibrada entre as categorias.
            loss = (
                sample_losses * sample_weights
            ).mean()

            if not torch.isfinite(loss):
                raise RuntimeError("Loss nao finita.")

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
            f"Epoca {epoch:02d}/{EPOCHS} | "
            f"Treino equilibrado: {train_loss:.4f} | "
            f"Validacao macro: {validation_loss:.4f} | "
            f"Validacao por token: "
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

        # Salva o melhor checkpoint conforme a validacao.
        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_type": "conditional_transformer",
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "vocab_size": tokenizer.vocab_size,
                    "model_config": {
                        "d_model": 32,
                        "n_heads": 4,
                        "n_layers": 2,
                        "context_length": 32,
                        "dropout": 0.1,
                    },
                    "condition_token_ids": list(
                        condition_token_ids.keys()
                    ),
                    "seed": SEED,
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
    # 8. RESTAURACAO DO MELHOR CHECKPOINT
    # ========================================================

    print("\n===== RESTAURANDO MELHOR MODELO =====")

    checkpoint = torch.load(
        MODEL_FILE,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("Checkpoint da epoca:", checkpoint["epoch"])

    # ========================================================
    # 9. AVALIACAO FINAL NO TESTE
    # ========================================================

    print("\n===== AVALIACAO FINAL NO TESTE =====")

    test_metrics = evaluate(
        model,
        test_loader,
        pad_id,
        condition_token_ids,
        DEVICE,
    )

    print(
        "Loss macro no teste:",
        f"{test_metrics['macro_loss']:.4f}"
    )

    print(
        "Loss por token no teste:",
        f"{test_metrics['token_loss']:.4f}"
    )

    print("\nLoss por condicao:")

    for condition, loss in test_metrics["condition_losses"].items():

        print(f"{condition}: {loss:.4f}")

    # ========================================================
    # 10. GERACAO DE EXEMPLOS
    # ========================================================

    torch.manual_seed(SEED)

    generated_examples = generate_examples(
        model,
        tokenizer,
        DEVICE,
    )

    # ========================================================
    # 11. SALVAMENTO DAS METRICAS
    # ========================================================

    results = {
        "model": "conditional_transformer",
        "seed": SEED,
        "device": str(DEVICE),
        "vocab_size": tokenizer.vocab_size,
        "parameters": parameter_count,
        "architecture": {
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 2,
            "context_length": 32,
            "dropout": 0.1,
        },
        "training": {
            "epochs_configured": EPOCHS,
            "best_epoch": best_epoch,
            "batch_size": 128,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "patience": PATIENCE,
            "best_validation_macro_loss": best_validation_loss,
        },
        "test_metrics": test_metrics,
        "generated_examples": generated_examples,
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

    print("\nTreinamento do Transformer concluido!")


if __name__ == "__main__":
    main()
