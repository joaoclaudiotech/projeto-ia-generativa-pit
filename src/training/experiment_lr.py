from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

# ============================================================
# 1. CAMINHOS E IMPORTACOES REUTILIZADAS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

SRC_DATA = ROOT_DIR / "src" / "data"
SRC_MODELS = ROOT_DIR / "src" / "models"
SRC_TRAINING = ROOT_DIR / "src" / "training"

for p in [str(SRC_DATA), str(SRC_MODELS), str(SRC_TRAINING), str(ROOT_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset import create_dataloaders
from tokenizer import CONDITION_TOKENS, PAD_TOKEN
from transformer import ConditionalTransformer
from train_transformer import (
    calculate_sample_losses,
    build_condition_weights,
    evaluate,
)

EXPERIMENTS_MODEL_DIR = ROOT_DIR / "models" / "experiments"
EXPERIMENTS_METRICS_DIR = ROOT_DIR / "reports" / "metrics" / "experiments"

# ============================================================
# 2. CONFIGURACOES PADRONIZADAS
# ============================================================

SEED = 42
BATCH_SIZE = 128
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
EPOCHS = 6
PATIENCE = 3

DEVICE = torch.device("cpu")

LEARNING_RATES = [1e-2, 1e-3, 1e-4]


# ============================================================
# 3. FUNCAO DE EXECUCAO DE UM EXPERIMENTO
# ============================================================

def train_experiment(
    learning_rate: float,
    train_loader,
    validation_loader,
    tokenizer,
    condition_weights: torch.Tensor,
    condition_token_ids: dict[int, str],
    pad_id: int,
    epochs: int = EPOCHS,
    patience: int = PATIENCE,
    seed: int = SEED,
) -> dict:
    """
    Executa um treinamento controlado para uma taxa de aprendizado especifica,
    mantendo rigorosamente todas as outras variaveis e sementes constantes.
    Avalia unicamente pelo conjunto de validacao.
    """
    lr_tag = f"{learning_rate:.0e}".replace("e-0", "e-").replace("e+", "e")
    model_checkpoint_path = EXPERIMENTS_MODEL_DIR / f"transformer_lr_{lr_tag}.pt"
    metrics_path = EXPERIMENTS_METRICS_DIR / f"transformer_lr_{lr_tag}.json"

    print("\n" + "=" * 60)
    print(f"INICIANDO EXPERIMENTO: Learning Rate = {learning_rate} ({lr_tag})")
    print(f"Seed: {seed} | Epocas: {epochs} | Batch: {BATCH_SIZE} | Clip: {GRAD_CLIP}")
    print("=" * 60)

    # Garante reprodutibilidade na inicializacao dos pesos
    torch.manual_seed(seed)

    model = ConditionalTransformer(
        vocab_size=tokenizer.vocab_size,
        d_model=32,
        n_heads=4,
        n_layers=2,
        context_length=32,
        dropout=0.1,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY,
    )

    best_val_macro_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()

        train_loss_sum = 0.0
        train_sample_count = 0

        for X, Y in train_loader:
            X = X.to(DEVICE)
            Y = Y.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            logits = model(X)
            sample_losses, _ = calculate_sample_losses(logits, Y, pad_id)
            sample_weights = condition_weights[X[:, 1]]
            loss = (sample_losses * sample_weights).mean()

            if not torch.isfinite(loss):
                print(f"AVISO: Loss nao finita na epoca {epoch} com lr={learning_rate}")
                break

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
            optimizer.step()

            train_loss_sum += loss.item() * len(X)
            train_sample_count += len(X)

        train_loss = train_loss_sum / max(train_sample_count, 1)

        # Avaliacao exclusiva no conjunto de validacao
        val_metrics = evaluate(
            model,
            validation_loader,
            pad_id,
            condition_token_ids,
            DEVICE,
        )

        val_macro_loss = val_metrics["macro_loss"]
        val_token_loss = val_metrics["token_loss"]
        epoch_elapsed = time.perf_counter() - epoch_start

        print(
            f"Epoca {epoch:02d}/{epochs} ({epoch_elapsed:.1f}s) | "
            f"Treino: {train_loss:.4f} | "
            f"Val Macro: {val_macro_loss:.4f} | "
            f"Val Token: {val_token_loss:.4f}"
        )

        epoch_record = {
            "epoch": epoch,
            "train_balanced_loss": train_loss,
            "validation_macro_loss": val_macro_loss,
            "validation_token_loss": val_token_loss,
            "validation_by_condition": val_metrics["condition_losses"],
            "epoch_duration_seconds": round(epoch_elapsed, 2),
        }
        history.append(epoch_record)

        # Selecao do melhor checkpoint estritamente pela validacao
        if val_macro_loss < best_val_macro_loss:
            best_val_macro_loss = val_macro_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_type": "conditional_transformer",
                    "experiment": f"lr_{lr_tag}",
                    "learning_rate": learning_rate,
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
                    "condition_token_ids": list(condition_token_ids.keys()),
                    "seed": seed,
                    "best_validation_macro_loss": best_val_macro_loss,
                },
                model_checkpoint_path,
            )
            print(f"  -> Novo melhor checkpoint salvo (Val Macro: {val_macro_loss:.4f})")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print(f"\nEarly stopping acionado apos {epochs_without_improvement} epocas sem melhora.")
            break

    total_duration = time.perf_counter() - start_time
    print(f"Experimento concluido em {total_duration:.1f}s. Melhor epoca: {best_epoch} (Val Macro: {best_val_macro_loss:.4f})")

    result = {
        "experiment": f"lr_{lr_tag}",
        "learning_rate": learning_rate,
        "seed": seed,
        "batch_size": BATCH_SIZE,
        "epochs_configured": epochs,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_macro_loss": best_val_macro_loss,
        "total_duration_seconds": round(total_duration, 2),
        "checkpoint_path": str(model_checkpoint_path.relative_to(ROOT_DIR)),
        "architecture": {
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 2,
            "context_length": 32,
            "dropout": 0.1,
            "parameters": 28836,
        },
        "history": history,
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)

    return result


# ============================================================
# 4. ORQUESTRACAO E COMPARACAO DOS EXPERIMENTOS
# ============================================================

def main():
    EXPERIMENTS_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENTS_METRICS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("FASE 6 — EXPERIMENTOS CONTROLADOS COM LEARNING RATES")
    print("=" * 60)

    # Carrega dataloaders reutilizando a implementacao oficial
    train_loader, validation_loader, _, tokenizer = create_dataloaders()
    pad_id = tokenizer.stoi[PAD_TOKEN]

    condition_token_ids = {
        tokenizer.stoi[token]: f"{theme}|{profile}"
        for (theme, profile), token in CONDITION_TOKENS.items()
    }

    condition_weights = build_condition_weights(tokenizer, DEVICE)

    experiment_results = {}

    for lr in LEARNING_RATES:
        res = train_experiment(
            learning_rate=lr,
            train_loader=train_loader,
            validation_loader=validation_loader,
            tokenizer=tokenizer,
            condition_weights=condition_weights,
            condition_token_ids=condition_token_ids,
            pad_id=pad_id,
            epochs=EPOCHS,
            patience=PATIENCE,
            seed=SEED,
        )
        experiment_results[f"lr_{lr}"] = res

    # Leitura do baseline historico (original com lr=3e-4) para comparacao
    original_metrics_path = ROOT_DIR / "reports" / "metrics" / "transformer_training.json"
    historical_reference = None
    if original_metrics_path.exists():
        with open(original_metrics_path, encoding="utf-8") as f:
            orig = json.load(f)
            historical_reference = {
                "experiment": "lr_3e-4_original",
                "learning_rate": orig["training"]["learning_rate"],
                "best_epoch": orig["training"]["best_epoch"],
                "best_validation_macro_loss": orig["training"]["best_validation_macro_loss"],
                "epochs_completed": orig["training"]["epochs_configured"],
            }

    # Determinacao do melhor experimento avaliado estritamente pela validacao
    sorted_experiments = sorted(
        experiment_results.values(),
        key=lambda x: x["best_validation_macro_loss"],
    )
    best_experiment = sorted_experiments[0]

    comparison_report = {
        "title": "Comparação Controlada de Learning Rates no Transformer Causal",
        "evaluation_criterion": "Menor validation_macro_loss no conjunto de validação",
        "constant_hyperparameters": {
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "weight_decay": WEIGHT_DECAY,
            "gradient_clipping": GRAD_CLIP,
            "max_epochs": EPOCHS,
            "patience": PATIENCE,
            "dataset_split": "Validação (names_validation.parquet)",
            "test_set_status": "Reservado intacto — não utilizado em hipótese alguma",
        },
        "best_learning_rate": best_experiment["learning_rate"],
        "best_experiment_tag": best_experiment["experiment"],
        "best_validation_macro_loss": best_experiment["best_validation_macro_loss"],
        "ranking": [
            {
                "rank": idx + 1,
                "experiment": exp["experiment"],
                "learning_rate": exp["learning_rate"],
                "best_epoch": exp["best_epoch"],
                "best_validation_macro_loss": exp["best_validation_macro_loss"],
                "total_duration_seconds": exp["total_duration_seconds"],
                "checkpoint": exp["checkpoint_path"],
            }
            for idx, exp in enumerate(sorted_experiments)
        ],
        "historical_reference_original": historical_reference,
        "experiments_detail": experiment_results,
    }

    comparison_file = EXPERIMENTS_METRICS_DIR / "lr_comparison.json"
    with open(comparison_file, "w", encoding="utf-8") as f:
        json.dump(comparison_report, f, ensure_ascii=False, indent=4)

    print("\n" + "=" * 60)
    print("RELATORIO COMPARATIVO FINAL (AVALIACAO POR VALIDACAO)")
    print("=" * 60)
    for item in comparison_report["ranking"]:
        print(
            f"Rank {item['rank']}: {item['experiment']} (LR={item['learning_rate']}) | "
            f"Melhor Val Macro: {item['best_validation_macro_loss']:.4f} (Epoca {item['best_epoch']}) | "
            f"Tempo: {item['total_duration_seconds']:.1f}s"
        )
    if historical_reference:
        print(
            f"Referencia Historica: lr={historical_reference['learning_rate']} (12 epocas) | "
            f"Val Macro: {historical_reference['best_validation_macro_loss']:.4f}"
        )
    print(f"\nRelatorio consolidado salvo em: {comparison_file}")


if __name__ == "__main__":
    main()
