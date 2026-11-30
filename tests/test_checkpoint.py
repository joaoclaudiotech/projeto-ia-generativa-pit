from __future__ import annotations

from pathlib import Path
import pytest
import torch

from src.models.inference import NameGenerator
from src.models.transformer import ConditionalTransformer


def test_checkpoint_file_exists_and_metadata(model_path: Path):
    """Verifica se o arquivo do checkpoint existe e contem as chaves essenciais."""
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
    }
    assert required_keys.issubset(set(checkpoint.keys())), f"Chaves faltantes no checkpoint: {set(checkpoint.keys())}"
    assert checkpoint["model_type"] == "conditional_transformer"
    assert checkpoint["vocab_size"] == 36
    assert checkpoint["epoch"] == 12


def test_checkpoint_architecture_compatibility(model_path: Path, shared_tokenizer):
    """Verifica se o state_dict do checkpoint e compativel com a classe ConditionalTransformer."""
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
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


def test_reproducible_inference_with_fixed_seed(shared_generator: NameGenerator):
    """Garante que duas inferencias independentes com a mesma semente gerem exatamente as mesmas sequencias."""
    seed = 1234
    condition = "brasileiro|popular"

    names_run1 = shared_generator.generate(condition=condition, num_names=4, seed=seed)
    names_run2 = shared_generator.generate(condition=condition, num_names=4, seed=seed)

    assert names_run1 == names_run2, f"Resultados divergiram com a mesma seed: {names_run1} != {names_run2}"
