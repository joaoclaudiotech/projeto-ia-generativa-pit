from __future__ import annotations

import json
from pathlib import Path
import pytest

from src.data.tokenizer import (
    NameTokenizer,
    SPECIAL_TOKENS,
    CONDITION_TOKENS,
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    UNK_TOKEN,
)


def test_special_tokens_integrity(shared_tokenizer: NameTokenizer):
    """Verifica se os tokens especiais obrigatorios estao presentes e nas primeiras posicoes."""
    assert shared_tokenizer.vocab_size == 36
    assert len(SPECIAL_TOKENS) == 9

    for idx, token in enumerate(SPECIAL_TOKENS):
        assert shared_tokenizer.itos[idx] == token
        assert shared_tokenizer.stoi[token] == idx


def test_valid_conditions_mapping(shared_tokenizer: NameTokenizer):
    """Verifica se todas as 5 condicoes oficiais estao no vocabulario e mapeadas."""
    expected_conditions = {
        ("biblico", "masculino"): "<biblico_masculino>",
        ("biblico", "feminino"): "<biblico_feminino>",
        ("brasileiro", "popular"): "<brasileiro_popular>",
        ("brasileiro", "intermediario"): "<brasileiro_intermediario>",
        ("brasileiro", "menos_comum"): "<brasileiro_menos_comum>",
    }

    assert CONDITION_TOKENS == expected_conditions

    for (theme, profile), token in expected_conditions.items():
        assert token in shared_tokenizer.stoi
        encoded = shared_tokenizer.encode("maria", theme, profile)
        # Primeiro e BOS, segundo deve ser o token da condicao
        assert encoded[0] == shared_tokenizer.stoi[BOS_TOKEN]
        assert encoded[1] == shared_tokenizer.stoi[token]
        assert encoded[-1] == shared_tokenizer.stoi[EOS_TOKEN]


def test_encode_decode_roundtrip(shared_tokenizer: NameTokenizer):
    """Verifica se encode seguido de decode preserva o nome original exatamente."""
    test_cases = [
        ("gabriel", "biblico", "masculino"),
        ("ester", "biblico", "feminino"),
        ("ana", "brasileiro", "popular"),
        ("valdemar", "brasileiro", "intermediario"),
        ("jurandir", "brasileiro", "menos_comum"),
    ]

    for name, theme, profile in test_cases:
        encoded = shared_tokenizer.encode(name, theme, profile)
        decoded = shared_tokenizer.decode(encoded)
        assert decoded == name


def test_unknown_characters_handling(shared_tokenizer: NameTokenizer):
    """Verifica se caracteres fora do vocabulario sao mapeados para UNK e decodificados com fallback."""
    # O caractere '@' e '#' nao estao no alfabeto
    name_with_unknown = "ana@#"
    encoded = shared_tokenizer.encode(name_with_unknown, "brasileiro", "popular")
    unk_id = shared_tokenizer.stoi[UNK_TOKEN]

    assert unk_id in encoded
    decoded = shared_tokenizer.decode(encoded)
    assert "\uFFFD" in decoded


def test_tokenizer_persistence_and_reload(shared_tokenizer: NameTokenizer, tmp_path: Path):
    """Valida salvamento em disco e recarregamento sem perdas."""
    temp_file = tmp_path / "temp_tokenizer.json"
    shared_tokenizer.save(temp_file)

    assert temp_file.exists()

    reloaded = NameTokenizer.load(temp_file)
    assert reloaded.vocab_size == shared_tokenizer.vocab_size
    assert reloaded.itos == shared_tokenizer.itos
    assert reloaded.stoi == shared_tokenizer.stoi
