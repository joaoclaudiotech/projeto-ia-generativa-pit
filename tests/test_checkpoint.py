from __future__ import annotations

import hashlib
from pathlib import Path
import pytest
import torch

from src.models.inference import DEFAULT_MODEL_PATH, NameGenerator
from src.models.transformer import ConditionalTransformer

from conftest import (
    HISTORICAL_CHECKPOINT,
    OFFICIAL_CHECKPOINT,
    OFFICIAL_CHECKPOINT_SHA256,
)


def test_checkpoint_file_exists_and_metadata(model_path: Path):
    """Verifica se o checkpoint oficial existe e contem os metadados esperados."""
    assert model_path.exists(), f"Checkpoint nao encontrado em {model_path}"
    assert model_path.stat().st_size > 0

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)

    required_keys = {
        "model_type",
        "epoch",
        "model_state_dict",
        "vocab_size",
        "model_config",
        "condition_token_ids",
        "seed",
        "learning_rate",
        "best_validation_macro_loss",
        "initial_weights_sha256",
        "protocol_version",
    }
    assert required_keys.issubset(set(checkpoint.keys())), f"Chaves faltantes no checkpoint: {set(checkpoint.keys())}"
    assert checkpoint["model_type"] == "conditional_transformer"
    assert checkpoint["vocab_size"] == 36
    assert checkpoint["epoch"] == 11
    assert checkpoint["seed"] == 42
    assert checkpoint["learning_rate"] == pytest.approx(1e-3)
    assert checkpoint["best_validation_macro_loss"] == pytest.approx(2.052469, abs=1e-6)
    assert checkpoint["protocol_version"] == "v2_matched_initialization_and_batch_order"
    assert checkpoint["model_config"] == {
        "d_model": 32,
        "n_heads": 4,
        "n_layers": 2,
        "context_length": 32,
        "dropout": 0.1,
    }
    parameters = sum(t.numel() for t in checkpoint["model_state_dict"].values())
    assert parameters == 28836


def test_official_checkpoint_sha256(model_path: Path):
    """O arquivo oficial precisa ser exatamente o checkpoint aprovado."""
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    assert digest == OFFICIAL_CHECKPOINT_SHA256


def test_api_default_model_is_official_checkpoint():
    """A inferencia (e portanto a API) carrega por padrao o checkpoint oficial."""
    assert DEFAULT_MODEL_PATH.resolve() == OFFICIAL_CHECKPOINT.resolve()


@pytest.mark.parametrize(
    "checkpoint_path",
    [OFFICIAL_CHECKPOINT, HISTORICAL_CHECKPOINT],
    ids=["oficial_v2_lr1e-3", "historico_transformer_best"],
)
def test_checkpoint_architecture_compatibility(checkpoint_path: Path, shared_tokenizer):
    """O state_dict de cada checkpoint deve ser compativel com ConditionalTransformer."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["model_config"]

    model = ConditionalTransformer(
        vocab_size=checkpoint["vocab_size"],
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        n_layers=config["n_layers"],
        context_length=config["context_length"],
        dropout=config["dropout"],
    )

    # Carregamento sem erros de chaves ausentes ou inesperadas
    load_result = model.load_state_dict(checkpoint["model_state_dict"])
    assert len(load_result.missing_keys) == 0, f"Chaves ausentes: {load_result.missing_keys}"
    assert len(load_result.unexpected_keys) == 0, f"Chaves inesperadas: {load_result.unexpected_keys}"
    assert checkpoint["vocab_size"] == shared_tokenizer.vocab_size


def test_reproducible_inference_with_fixed_seed(shared_generator: NameGenerator):
    """Garante que duas inferencias independentes com a mesma semente gerem exatamente as mesmas sequencias."""
    seed = 1234
    condition = "brasileiro|popular"

    names_run1 = shared_generator.generate(condition=condition, num_names=4, seed=seed)
    names_run2 = shared_generator.generate(condition=condition, num_names=4, seed=seed)

    assert names_run1 == names_run2, f"Resultados divergiram com a mesma seed: {names_run1} != {names_run2}"
