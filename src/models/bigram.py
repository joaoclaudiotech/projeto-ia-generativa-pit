from __future__ import annotations

import torch
import torch.nn as nn


class ConditionalBigramLanguageModel(nn.Module):
    """
    Aprende P(proximo_token | token_atual, condicao).

    A condicao permanece disponivel em todas as posicoes.
    """

    def __init__(
        self,
        vocab_size: int,
        condition_token_ids: list[int],
    ) -> None:

        super().__init__()

        self.vocab_size = vocab_size
        self.num_conditions = len(condition_token_ids)

        condition_lookup = torch.full(
            (vocab_size,),
            -1,
            dtype=torch.long,
        )

        for index, token_id in enumerate(condition_token_ids):
            condition_lookup[token_id] = index

        self.register_buffer(
            "condition_lookup",
            condition_lookup,
        )

        self.bigram_table = nn.Embedding(
            self.num_conditions * vocab_size,
            vocab_size,
        )

    def forward(self, idx: torch.Tensor) -> torch.Tensor:

        if idx.ndim != 2 or idx.size(1) < 2:
            raise ValueError("Entrada deve ter formato [B, T], com T >= 2.")

        condition_ids = idx[:, 1]

        condition_indices = self.condition_lookup[condition_ids]

        if torch.any(condition_indices < 0):
            raise ValueError("Token de condicao invalido.")

        context_ids = (
            idx
            + condition_indices.unsqueeze(1) * self.vocab_size
        )

        return self.bigram_table(context_ids)


if __name__ == "__main__":

    from pathlib import Path
    import json

    root = Path(__file__).resolve().parents[2]

    with open(
        root / "data" / "processed" / "tokenizer.json",
        encoding="utf-8"
    ) as file:
        data = json.load(file)

    stoi = {
        token: index
        for index, token in enumerate(data["vocabulary"])
    }

    conditions = [
        "<biblico_masculino>",
        "<biblico_feminino>",
        "<brasileiro_popular>",
        "<brasileiro_intermediario>",
        "<brasileiro_menos_comum>",
    ]

    condition_ids = [stoi[token] for token in conditions]

    model = ConditionalBigramLanguageModel(
        vocab_size=len(stoi),
        condition_token_ids=condition_ids,
    )

    X = torch.randint(0, len(stoi), (8, 11))

    X[:, 0] = stoi["<bos>"]
    X[:, 1] = torch.tensor(
        condition_ids + condition_ids[:3]
    )

    logits = model(X)

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("Entrada:", tuple(X.shape))
    print("Saida:", tuple(logits.shape))
    print("Parametros:", parameters)

    assert logits.shape == (8, 11, len(stoi))
    assert parameters == 6480

    print("Bigram condicional validado!")
