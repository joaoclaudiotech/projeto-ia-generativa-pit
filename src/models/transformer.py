from __future__ import annotations

import json
from pathlib import Path
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. CONFIGURACOES
# ============================================================

D_MODEL = 32
N_HEADS = 4
N_LAYERS = 2
CONTEXT_LENGTH = 32
DROPOUT = 0.1


# ============================================================
# 2. ATENCAO CAUSAL
# ============================================================

class CausalSelfAttention(nn.Module):
    """
    Self-attention multi-cabeca com mascara causal.

    Cada posicao pode consultar apenas a si mesma
    e as posicoes anteriores.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        context_length: int,
        dropout: float,
    ) -> None:

        super().__init__()

        if d_model % n_heads != 0:
            raise ValueError(
                "d_model precisa ser divisivel por n_heads."
            )

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.qkv = nn.Linear(
            d_model,
            3 * d_model,
        )

        self.projection = nn.Linear(
            d_model,
            d_model,
        )

        self.attention_dropout = nn.Dropout(dropout)
        self.residual_dropout = nn.Dropout(dropout)

        # Matriz triangular inferior:
        # True = pode atender
        # False = futuro bloqueado
        causal_mask = torch.tril(
            torch.ones(
                context_length,
                context_length,
                dtype=torch.bool,
            )
        )

        self.register_buffer(
            "causal_mask",
            causal_mask,
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        batch_size, sequence_length, d_model = x.shape

        if sequence_length > self.causal_mask.size(0):
            raise ValueError(
                "Sequencia maior que o contexto permitido."
            )

        # Projeta Q, K e V simultaneamente.
        qkv = self.qkv(x)

        qkv = qkv.view(
            batch_size,
            sequence_length,
            3,
            self.n_heads,
            self.head_dim,
        )

        qkv = qkv.permute(2, 0, 3, 1, 4)

        Q, K, V = qkv.unbind(0)

        # Scaled Dot-Product Attention.
        scores = (
            Q @ K.transpose(-2, -1)
        ) / math.sqrt(self.head_dim)

        # Aplica mascara causal.
        mask = self.causal_mask[
            :sequence_length,
            :sequence_length
        ]

        scores = scores.masked_fill(
            ~mask,
            torch.finfo(scores.dtype).min,
        )

        attention = F.softmax(
            scores,
            dim=-1,
        )

        attention = self.attention_dropout(attention)

        output = attention @ V

        # Junta novamente as cabecas.
        output = output.transpose(1, 2).contiguous()

        output = output.view(
            batch_size,
            sequence_length,
            d_model,
        )

        output = self.projection(output)

        return self.residual_dropout(output)


# ============================================================
# 3. FEED FORWARD
# ============================================================

class FeedForward(nn.Module):
    """
    Rede neural aplicada individualmente
    a cada posicao da sequencia.
    """

    def __init__(
        self,
        d_model: int,
        dropout: float,
    ) -> None:

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


# ============================================================
# 4. TRANSFORMER BLOCK
# ============================================================

class TransformerBlock(nn.Module):
    """
    Bloco Transformer pre-LayerNorm.

    Inclui:
    - Self-attention causal
    - Feed Forward
    - LayerNorm
    - Conexoes residuais
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        context_length: int,
        dropout: float,
    ) -> None:

        super().__init__()

        self.ln1 = nn.LayerNorm(d_model)

        self.attention = CausalSelfAttention(
            d_model,
            n_heads,
            context_length,
            dropout,
        )

        self.ln2 = nn.LayerNorm(d_model)

        self.feed_forward = FeedForward(
            d_model,
            dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # Primeira conexao residual: atencao.
        x = x + self.attention(
            self.ln1(x)
        )

        # Segunda conexao residual: feed forward.
        x = x + self.feed_forward(
            self.ln2(x)
        )

        return x


# ============================================================
# 5. TRANSFORMER CONDICIONAL
# ============================================================

class ConditionalTransformer(nn.Module):
    """
    MiniGPT causal de caracteres condicionado por tema e perfil.

    A condicao entra como um token especial no inicio
    da sequencia, permitindo que a atencao a utilize
    durante toda a geracao.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        n_layers: int = N_LAYERS,
        context_length: int = CONTEXT_LENGTH,
        dropout: float = DROPOUT,
    ) -> None:

        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.context_length = context_length
        self.n_heads = n_heads
        self.n_layers = n_layers

        # Embeddings dos tokens.
        self.token_embedding = nn.Embedding(
            vocab_size,
            d_model,
        )

        # Embeddings das posicoes.
        self.position_embedding = nn.Embedding(
            context_length,
            d_model,
        )

        self.embedding_dropout = nn.Dropout(dropout)

        # Blocos Transformer empilhados.
        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model,
                n_heads,
                context_length,
                dropout,
            )
            for _ in range(n_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)

        # Projeta a representacao para o vocabulario.
        self.language_model_head = nn.Linear(
            d_model,
            vocab_size,
        )

        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:

        if isinstance(module, nn.Linear):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )

    def forward(self, idx: torch.Tensor) -> torch.Tensor:

        if idx.ndim != 2:
            raise ValueError(
                "A entrada precisa ter formato [B, T]."
            )

        batch_size, sequence_length = idx.shape

        if sequence_length > self.context_length:
            raise ValueError(
                "Sequencia maior que o contexto do modelo."
            )

        if sequence_length < 2:
            raise ValueError(
                "A sequencia precisa conter BOS e condicao."
            )

        # Token embeddings.
        token_embeddings = self.token_embedding(idx)

        # Positional embeddings.
        positions = torch.arange(
            sequence_length,
            device=idx.device,
        )

        position_embeddings = self.position_embedding(
            positions
        )

        # Soma os dois embeddings.
        x = token_embeddings + position_embeddings

        x = self.embedding_dropout(x)

        # Passa pelos blocos Transformer.
        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)

        logits = self.language_model_head(x)

        return logits


# ============================================================
# 6. TESTE DE GERACAO
# ============================================================

@torch.no_grad()
def generate(
    model: ConditionalTransformer,
    prompt: torch.Tensor,
    allowed_token_ids: list[int],
    eos_id: int,
    max_new_tokens: int = 20,
    temperature: float = 0.8,
    top_k: int = 8,
) -> torch.Tensor:
    """
    Gera tokens a partir de BOS + condicao.

    Somente caracteres e EOS podem ser amostrados.
    """

    if temperature <= 0:
        raise ValueError("A temperatura precisa ser positiva.")

    if prompt.ndim != 2 or prompt.size(1) != 2:
        raise ValueError(
            "Prompt esperado: [BOS, condicao]."
        )

    if len(allowed_token_ids) == 0:
        raise ValueError("Nenhum token permitido para gerar.")

    device = next(model.parameters()).device

    idx = prompt.to(device)

    was_training = model.training
    model.eval()

    for _ in range(max_new_tokens):

        # Preserva os dois tokens iniciais de controle.
        # Se necessário, mantém apenas os caracteres mais recentes.
        if idx.size(1) > model.context_length:

            recent_chars = idx[
                :,
                -(model.context_length - 2):
            ]

            idx_cond = torch.cat(
                [idx[:, :2], recent_chars],
                dim=1,
            )

        else:
            idx_cond = idx

        logits = model(idx_cond)

        next_logits = logits[:, -1, :]

        candidate_ids = torch.tensor(
            allowed_token_ids,
            dtype=torch.long,
            device=device,
        )

        candidate_logits = (
            next_logits[:, candidate_ids] / temperature
        )

        if 0 < top_k < len(allowed_token_ids):

            values, indices = torch.topk(
                candidate_logits,
                k=top_k,
                dim=-1,
            )

            candidate_logits = values
            candidate_ids = candidate_ids[indices[0]]

        probabilities = F.softmax(
            candidate_logits,
            dim=-1,
        )

        selected_index = torch.multinomial(
            probabilities,
            num_samples=1,
        )

        next_token = candidate_ids[selected_index]

        idx = torch.cat(
            [idx, next_token],
            dim=1,
        )

        if next_token.item() == eos_id:
            break

    model.train(was_training)

    return idx


# ============================================================
# 7. TESTES DA ARQUITETURA
# ============================================================

def main() -> None:

    print("=" * 60)
    print("GERADOR CONDICIONAL DE NOMES")
    print("TESTE DO TRANSFORMER")
    print("=" * 60)

    root = Path(__file__).resolve().parents[2]

    tokenizer_file = (
        root / "data" / "processed" / "tokenizer.json"
    )

    with open(tokenizer_file, encoding="utf-8") as file:
        tokenizer_data = json.load(file)

    vocabulary = tokenizer_data["vocabulary"]

    stoi = {
        token: index
        for index, token in enumerate(vocabulary)
    }

    vocab_size = len(vocabulary)

    torch.manual_seed(42)

    model = ConditionalTransformer(
        vocab_size=vocab_size,
    )

    # Testa o forward pass.
    X = torch.tensor(
        [
            [
                stoi["<bos>"],
                stoi["<biblico_feminino>"],
                stoi["a"],
                stoi["b"],
                stoi["i"],
            ],
            [
                stoi["<bos>"],
                stoi["<brasileiro_popular>"],
                stoi["m"],
                stoi["a"],
                stoi["r"],
            ],
        ],
        dtype=torch.long,
    )

    logits = model(X)

    parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("\n===== FORWARD PASS =====")
    print("Entrada:", tuple(X.shape))
    print("Saida:", tuple(logits.shape))

    print("\n===== HIPERPARAMETROS =====")
    print("d_model:", model.d_model)
    print("n_heads:", model.n_heads)
    print("n_layers:", model.n_layers)
    print("Contexto:", model.context_length)
    print("Dropout:", DROPOUT)
    print("Vocabulario:", model.vocab_size)
    print("Parametros:", parameters)

    assert logits.shape == (2, 5, vocab_size)
    assert parameters == 28836

    # --------------------------------------------------------
    # Teste causal:
    # uma alteracao no futuro nao pode mudar o passado.
    # --------------------------------------------------------

    print("\n===== TESTE DA MASCARA CAUSAL =====")

    model.eval()

    sequence_a = torch.tensor(
        [[
            stoi["<bos>"],
            stoi["<biblico_feminino>"],
            stoi["a"],
            stoi["b"],
            stoi["c"],
        ]]
    )

    sequence_b = torch.tensor(
        [[
            stoi["<bos>"],
            stoi["<biblico_feminino>"],
            stoi["a"],
            stoi["b"],
            stoi["z"],
        ]]
    )

    logits_a = model(sequence_a)
    logits_b = model(sequence_b)

    # As quatro primeiras posicoes nao podem conhecer
    # o caractere diferente na ultima posicao.
    causal_ok = torch.allclose(
        logits_a[:, :4, :],
        logits_b[:, :4, :],
        atol=1e-6,
    )

    print("Passado independente do futuro:", causal_ok)

    assert causal_ok

    # --------------------------------------------------------
    # Teste da funcao de geracao.
    # O modelo ainda nao foi treinado.
    # --------------------------------------------------------

    print("\n===== TESTE DA GERACAO =====")

    character_ids = [
        stoi[token]
        for token in tokenizer_data["vocabulary"]
        if token not in [
            "<pad>",
            "<unk>",
            "<bos>",
            "<eos>",
            "<biblico_masculino>",
            "<biblico_feminino>",
            "<brasileiro_popular>",
            "<brasileiro_intermediario>",
            "<brasileiro_menos_comum>",
        ]
    ]

    allowed_ids = character_ids + [stoi["<eos>"]]

    prompt = torch.tensor(
        [[
            stoi["<bos>"],
            stoi["<biblico_feminino>"],
        ]]
    )

    generated = generate(
        model=model,
        prompt=prompt,
        allowed_token_ids=allowed_ids,
        eos_id=stoi["<eos>"],
        max_new_tokens=10,
        temperature=0.8,
        top_k=8,
    )

    print("Sequencia gerada:", generated.tolist())

    print("\nTodos os testes do Transformer passaram!")


if __name__ == "__main__":
    main()
