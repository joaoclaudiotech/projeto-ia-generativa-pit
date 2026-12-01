"""
Avaliacao final, unica, do checkpoint aprovado no conjunto de TESTE.

Decisao registrada em: reports/model_selection_decision.md

Este script NAO treina, NAO gera amostras e NAO reimplementa a metrica:
reutiliza ``evaluate`` de src/training/train_transformer.py (a mesma funcao
usada na validacao dos experimentos v2 e na avaliacao de teste do
Transformer original), ``NamesDataset`` e ``collate_batch`` de
src/data/dataset.py e ``ConditionalTransformer`` de src/models/transformer.py.

Modos:
    --split validation   Sanidade: reproduz a macro loss de validacao
                         registrada (2,052469). So imprime; nao grava nada.
    --split test         Avaliacao final unica. Grava o JSON de resultado
                         e se recusa a rodar se ele ja existir.

Travas:
    - SHA-256 do checkpoint precisa ser o aprovado.
    - Arquivo de teste precisa ter 13.102 linhas, todas com split == "test",
      e nenhum nome em comum com treino ou validacao.
    - O JSON de saida e criado em modo exclusivo ("x"): nunca sobrescreve.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import pandas as pd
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

from dataset import (  # noqa: E402
    BATCH_SIZE,
    TEST_FILE,
    TRAIN_FILE,
    VALIDATION_FILE,
    NamesDataset,
    collate_batch,
)
from tokenizer import (  # noqa: E402
    CONDITION_TOKENS,
    PAD_TOKEN,
    TOKENIZER_FILE,
    NameTokenizer,
)
from transformer import ConditionalTransformer  # noqa: E402
from train_transformer import evaluate  # noqa: E402


# ============================================================
# 1. CONFIGURACAO
# ============================================================

CHECKPOINT = ROOT / "models" / "experiments_v2" / "transformer_lr_1e-3_v2.pt"
EXPECTED_SHA256 = (
    "b08406b01f6bf3c5dbbae6d28c4e770db092a08111cc9f987212c12a3c80a853"
)
EXPECTED_VALIDATION_MACRO = 2.0524691200397447
EXPECTED_TEST_ROWS = 13102

OUTPUT_DIR = ROOT / "reports" / "metrics" / "final_evaluation"
OUTPUT_JSON = OUTPUT_DIR / "final_test_evaluation.json"
DECISION_FILE = ROOT / "reports" / "model_selection_decision.md"

DEVICE = torch.device("cpu")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


# ============================================================
# 2. CARREGAMENTO DO MODELO APROVADO
# ============================================================

def load_approved_model(tokenizer: NameTokenizer):
    checkpoint_sha = sha256_of(CHECKPOINT)
    if checkpoint_sha != EXPECTED_SHA256:
        raise RuntimeError(
            f"SHA-256 do checkpoint diferente do aprovado: {checkpoint_sha}"
        )

    checkpoint = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)

    if checkpoint["vocab_size"] != tokenizer.vocab_size:
        raise RuntimeError("vocab_size do checkpoint difere do tokenizer.")

    expected_condition_ids = [
        tokenizer.stoi[token] for token in CONDITION_TOKENS.values()
    ]
    if list(checkpoint.get("condition_token_ids", [])) != expected_condition_ids:
        raise RuntimeError("IDs de condicao do checkpoint diferem do tokenizer.")

    model = ConditionalTransformer(
        vocab_size=checkpoint["vocab_size"],
        **checkpoint["model_config"],
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(DEVICE)
    model.eval()

    parameters = sum(p.numel() for p in model.parameters())

    return model, checkpoint, checkpoint_sha, parameters


# ============================================================
# 3. INTEGRIDADE DO SPLIT
# ============================================================

def check_test_split_integrity() -> dict:
    test_df = pd.read_parquet(TEST_FILE)

    if len(test_df) != EXPECTED_TEST_ROWS:
        raise RuntimeError(
            f"Teste com {len(test_df)} linhas; esperado {EXPECTED_TEST_ROWS}."
        )
    if "split" in test_df.columns and not test_df["split"].eq("test").all():
        raise RuntimeError("Arquivo de teste contem linhas de outro split.")

    # Treino e validacao sao lidos SOMENTE para checar vazamento de nomes.
    test_keys = set(test_df["name_key"])
    train_keys = set(pd.read_parquet(TRAIN_FILE, columns=["name_key"])["name_key"])
    validation_keys = set(
        pd.read_parquet(VALIDATION_FILE, columns=["name_key"])["name_key"]
    )
    overlap_train = len(test_keys & train_keys)
    overlap_validation = len(test_keys & validation_keys)
    if overlap_train or overlap_validation:
        raise RuntimeError(
            f"Vazamento de nomes: treino={overlap_train}, "
            f"validacao={overlap_validation}."
        )

    by_condition = (
        test_df.groupby(["theme", "profile"]).size().to_dict()
    )

    return {
        "file": rel(TEST_FILE),
        "sha256": sha256_of(TEST_FILE),
        "rows": int(len(test_df)),
        "unique_name_keys": int(test_df["name_key"].nunique()),
        "examples_by_condition": {
            f"{theme}|{profile}": int(count)
            for (theme, profile), count in sorted(by_condition.items())
        },
        "name_overlap_with_train": overlap_train,
        "name_overlap_with_validation": overlap_validation,
    }


# ============================================================
# 4. AVALIACAO (METRICA EXISTENTE)
# ============================================================

def build_loader(file_path: Path, tokenizer: NameTokenizer):
    dataset = NamesDataset(file_path, tokenizer)
    pad_id = tokenizer.stoi[PAD_TOKEN]
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=partial(collate_batch, pad_id=pad_id),
    )
    return dataset, loader, pad_id


def count_target_tokens(loader, pad_id: int) -> int:
    """Conta os alvos que participam da loss (os mesmos que evaluate usa)."""
    return int(sum(Y.ne(pad_id).sum().item() for _, Y in loader))


def run(split: str) -> None:
    tokenizer = NameTokenizer.load(TOKENIZER_FILE)
    model, checkpoint, checkpoint_sha, parameters = load_approved_model(tokenizer)

    condition_token_ids = {
        tokenizer.stoi[token]: f"{theme}|{profile}"
        for (theme, profile), token in CONDITION_TOKENS.items()
    }

    if split == "validation":
        _, loader, pad_id = build_loader(VALIDATION_FILE, tokenizer)
        result = evaluate(model, loader, pad_id, condition_token_ids, DEVICE)
        difference = result["macro_loss"] - EXPECTED_VALIDATION_MACRO
        print("SANIDADE (validacao, nada gravado)")
        print(f"  macro_loss: {result['macro_loss']:.10f}")
        print(f"  registrado: {EXPECTED_VALIDATION_MACRO:.10f}")
        print(f"  diferenca : {difference:+.2e}")
        print(f"  token_loss: {result['token_loss']:.10f}")
        return

    # ---------------- AVALIACAO FINAL NO TESTE ----------------
    if OUTPUT_JSON.exists():
        raise SystemExit(
            f"ABORTADO: {rel(OUTPUT_JSON)} ja existe. "
            "A avaliacao final no teste so pode ser feita uma vez."
        )
    if not DECISION_FILE.is_file():
        raise SystemExit("ABORTADO: decisao do checkpoint nao registrada.")

    split_info = check_test_split_integrity()
    dataset, loader, pad_id = build_loader(TEST_FILE, tokenizer)

    if len(dataset) != EXPECTED_TEST_ROWS:
        raise RuntimeError("Numero de exemplos carregados difere do arquivo.")

    started_at = datetime.now(timezone.utc)
    start = time.perf_counter()
    result = evaluate(model, loader, pad_id, condition_token_ids, DEVICE)
    elapsed = time.perf_counter() - start
    target_tokens = count_target_tokens(loader, pad_id)

    output = {
        "title": "Avaliacao final unica no conjunto de teste",
        "evaluated_at_utc": started_at.isoformat(),
        "decision_record": rel(DECISION_FILE),
        "decision_record_sha256": sha256_of(DECISION_FILE),
        "checkpoint": {
            "path": rel(CHECKPOINT),
            "sha256": checkpoint_sha,
            "experiment": checkpoint.get("experiment"),
            "protocol_version": checkpoint.get("protocol_version"),
            "epoch": checkpoint.get("epoch"),
            "learning_rate": checkpoint.get("learning_rate"),
            "seed": checkpoint.get("seed"),
            "model_config": checkpoint.get("model_config"),
            "vocab_size": checkpoint.get("vocab_size"),
            "parameters": parameters,
            "best_validation_macro_loss": checkpoint.get(
                "best_validation_macro_loss"
            ),
        },
        "test_split": split_info,
        "metrics": {
            "test_token_loss": result["token_loss"],
            "test_macro_loss": result["macro_loss"],
            "test_condition_losses": result["condition_losses"],
            "examples_evaluated": len(dataset),
            "target_tokens_evaluated": target_tokens,
            "evaluation_seconds": round(elapsed, 3),
        },
        "procedure": {
            "script": rel(Path(__file__).resolve()),
            "metric_function": "src/training/train_transformer.py::evaluate",
            "dataset_class": "src/data/dataset.py::NamesDataset",
            "batch_size": BATCH_SIZE,
            "shuffle": False,
            "device": str(DEVICE),
            "model_mode": "eval (dropout desligado), torch.no_grad",
            "token_loss": "entropia cruzada media por token alvo, sem PAD",
            "macro_loss": (
                "media simples das 5 losses por condicao; loss por condicao = "
                "media das losses por nome (media por token de cada nome)"
            ),
            "condition_token_not_predicted": True,
            "samples_generated": False,
            "training_executed": False,
            "other_checkpoints_evaluated_on_test": False,
            "single_run": True,
        },
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "x", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=4)

    print("AVALIACAO FINAL NO TESTE CONCLUIDA")
    print(json.dumps(output["metrics"], ensure_ascii=False, indent=4))
    print("Salvo em:", rel(OUTPUT_JSON))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    args = parser.parse_args()
    run(args.split)


if __name__ == "__main__":
    main()
