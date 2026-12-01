from __future__ import annotations

import pytest

from src.models.inference import (
    NameGenerator,
    normalize_condition,
    CANONICAL_CONDITIONS,
)


def test_generation_all_five_conditions(shared_generator: NameGenerator):
    """Verifica se o gerador produz nomes nao-vazios para todas as 5 condicoes oficiais."""
    conditions = shared_generator.get_supported_conditions()
    assert len(conditions) == 5

    for condition in conditions:
        names = shared_generator.generate(condition=condition, num_names=3, seed=42)
        assert len(names) == 3
        for name in names:
            assert isinstance(name, str)
            assert len(name) >= 2, f"Nome gerado com comprimento insuficiente ({name})"
            assert name.isalpha() or " " in name, f"Nome contem caracteres anomalos: {name}"


def test_invalid_condition_rejection(shared_generator: NameGenerator):
    """Verifica se condicoes invalidas sao categoricamente rejeitadas com ValueError."""
    invalid_inputs = [
        "condicao_falsa",
        "biblico|inexistente",
        "brasileiro_alien",
        "",
        ("invalido", "desconhecido"),
    ]

    for inv in invalid_inputs:
        with pytest.raises(ValueError):
            shared_generator.generate(condition=inv, num_names=1)


def test_parameter_validations(shared_generator: NameGenerator):
    """Verifica se parametros incorretos de amostragem sao rejeitados."""
    condition = "brasileiro|popular"

    # num_names < 1
    with pytest.raises(ValueError, match="num_names"):
        shared_generator.generate(condition=condition, num_names=0)

    # temperature <= 0
    with pytest.raises(ValueError, match="temperature"):
        shared_generator.generate(condition=condition, temperature=0.0)

    with pytest.raises(ValueError, match="temperature"):
        shared_generator.generate(condition=condition, temperature=-1.0)

    # top_k < 1
    with pytest.raises(ValueError, match="top_k"):
        shared_generator.generate(condition=condition, top_k=0)


def test_prevention_of_empty_names(shared_generator: NameGenerator):
    """Garante que a geracao nao retorne strings vazias, mesmo em temperaturas variadas."""
    for temp in [0.3, 0.8, 1.2]:
        names = shared_generator.generate(
            condition="biblico|feminino",
            num_names=5,
            temperature=temp,
            min_chars=2,
            seed=42,
        )
        assert len(names) == 5
        for name in names:
            assert len(name.strip()) >= 2, f"Nome vazio ou muito curto gerado: '{name}'"


def test_independent_loading_functionality():
    """Garante que NameGenerator carrega, sem argumentos, o checkpoint oficial."""
    gen = NameGenerator()
    assert gen.model is not None
    assert gen.tokenizer is not None
    assert gen.checkpoint_epoch == 11
    assert gen.model.context_length == 32
    assert sum(p.numel() for p in gen.model.parameters()) == 28836

    names = gen.generate("brasileiro|popular", num_names=1, seed=99)
    assert len(names) == 1
    assert len(names[0]) >= 2


def test_historical_checkpoint_still_loads(historical_model_path, tokenizer_path):
    """Compatibilidade: o checkpoint historico (Transformer original) ainda carrega na inferencia."""
    gen = NameGenerator(model_path=historical_model_path, tokenizer_path=tokenizer_path)
    assert gen.checkpoint_epoch == 12

    names = gen.generate("brasileiro|popular", num_names=1, seed=99)
    assert len(names) == 1
    assert len(names[0]) >= 2
