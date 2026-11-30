from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from src.models.transformer import ConditionalTransformer


@pytest.fixture
def sample_model(shared_tokenizer) -> ConditionalTransformer:
    torch.manual_seed(42)
    return ConditionalTransformer(
        vocab_size=shared_tokenizer.vocab_size,
        d_model=32,
        n_heads=4,
        n_layers=2,
        context_length=32,
        dropout=0.0,
    )


def test_transformer_forward_pass_and_shapes(sample_model: ConditionalTransformer, shared_tokenizer):
    """Verifica se o forward pass produz logits com shape [B, T, V] correto."""
    batch_size = 3
    seq_len = 6
    # Gera sequencia com pelo menos BOS e condicao
    X = torch.randint(low=0, high=shared_tokenizer.vocab_size, size=(batch_size, seq_len))

    logits = sample_model(X)

    assert logits.shape == (batch_size, seq_len, shared_tokenizer.vocab_size)
    assert not torch.isnan(logits).any(), "Logits contem NaN"
    assert not torch.isinf(logits).any(), "Logits contem Inf"


def test_transformer_causal_mask(sample_model: ConditionalTransformer, shared_tokenizer):
    """
    Testa a propriedade causal:
    Uma alteracao em uma posicao futura nao pode afetar os logits das posicoes passadas.
    """
    sample_model.eval()

    # Cria duas sequencias que sao identicas nas primeiras 4 posicoes e diferem apenas na 5a posicao
    seq_a = torch.tensor([[2, 4, 10, 15, 20]], dtype=torch.long)
    seq_b = torch.tensor([[2, 4, 10, 15, 30]], dtype=torch.long)

    with torch.no_grad():
        logits_a = sample_model(seq_a)
        logits_b = sample_model(seq_b)

    # Logits para as posicoes 0, 1, 2, 3 devem ser identicos
    causal_preserved = torch.allclose(
        logits_a[:, :4, :],
        logits_b[:, :4, :],
        atol=1e-6,
    )

    assert causal_preserved, "A mascara causal falhou: o futuro vazou para o passado!"


def test_transformer_backward_pass_and_gradients(sample_model: ConditionalTransformer, shared_tokenizer):
    """Verifica o backward pass e se todos os parametros recebem gradientes validos e nao-nulos."""
    sample_model.train()

    X = torch.tensor([[2, 4, 10, 15, 20]], dtype=torch.long)
    Y = torch.tensor([[4, 10, 15, 20, 3]], dtype=torch.long)

    logits = sample_model(X)
    vocab_size = shared_tokenizer.vocab_size

    loss = F.cross_entropy(logits.view(-1, vocab_size), Y.view(-1))
    assert torch.isfinite(loss), "Loss nao finita no treino"

    sample_model.zero_grad()
    loss.backward()

    # Verifica se os gradientes existem e sao validos
    for name, param in sample_model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Parametro sem gradiente: {name}"
            assert not torch.isnan(param.grad).any(), f"Gradiente NaN no parametro: {name}"
            # Pelo menos algum valor diferente de zero no gradiente
            assert param.grad.abs().sum().item() > 0.0, f"Gradiente zerado no parametro: {name}"
