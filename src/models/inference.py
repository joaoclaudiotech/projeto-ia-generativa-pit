from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

import torch
import torch.nn.functional as F

# ============================================================
# 1. RESOLUCAO DE CAMINHOS DO PROJETO
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.tokenizer import (
    NameTokenizer,
    CONDITION_TOKENS,
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    UNK_TOKEN,
    SPECIAL_TOKENS,
)
from src.models.transformer import ConditionalTransformer


DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "experiments_v2" / "transformer_lr_1e-3_v2.pt"
DEFAULT_TOKENIZER_PATH = ROOT_DIR / "data" / "processed" / "tokenizer.json"


# ============================================================
# 2. MAPEAMENTO E PADRONIZACAO DAS CONDICOES
# ============================================================

# Mapeia formatos alternativos de entrada para o par canonico (theme, profile)
CANONICAL_CONDITIONS: dict[str, tuple[str, str]] = {
    # Formato com pipe
    "biblico|masculino": ("biblico", "masculino"),
    "biblico|feminino": ("biblico", "feminino"),
    "brasileiro|popular": ("brasileiro", "popular"),
    "brasileiro|intermediario": ("brasileiro", "intermediario"),
    "brasileiro|menos_comum": ("brasileiro", "menos_comum"),
    # Formato com underscore
    "biblico_masculino": ("biblico", "masculino"),
    "biblico_feminino": ("biblico", "feminino"),
    "brasileiro_popular": ("brasileiro", "popular"),
    "brasileiro_intermediario": ("brasileiro", "intermediario"),
    "brasileiro_menos_comum": ("brasileiro", "menos_comum"),
    # Formato com espaco
    "biblico masculino": ("biblico", "masculino"),
    "biblico feminino": ("biblico", "feminino"),
    "brasileiro popular": ("brasileiro", "popular"),
    "brasileiro intermediario": ("brasileiro", "intermediario"),
    "brasileiro menos comum": ("brasileiro", "menos_comum"),
}


def normalize_condition(condition: str | tuple[str, str]) -> tuple[str, str]:
    """
    Normaliza a condicao informada para a tupla canonica (theme, profile).
    Lanca ValueError caso a condicao nao seja valida.
    """
    if isinstance(condition, tuple):
        if len(condition) != 2:
            raise ValueError(
                f"Condicao em formato tupla deve conter exatamente 2 elementos: {condition}"
            )
        theme, profile = condition[0].strip().lower(), condition[1].strip().lower()
        key = f"{theme}|{profile}"
    elif isinstance(condition, str):
        key = condition.strip().lower()
    else:
        raise TypeError(
            f"Tipo de condicao invalido ({type(condition).__name__}). Esperado str ou tuple[str, str]."
        )

    if key in CANONICAL_CONDITIONS:
        return CANONICAL_CONDITIONS[key]

    valid_list = list(CANONICAL_CONDITIONS.keys())[:5]
    raise ValueError(
        f"Condicao desconhecida: '{condition}'. Opcoes validas: {valid_list}"
    )


# ============================================================
# 3. CLASSE DE INFERENCIA INDEPENDENTE
# ============================================================

class NameGenerator:
    """
    Gerador independente de nomes condicionados baseado no Transformer treinado.

    Carrega o checkpoint principal do experimento controlado v2 e o tokenizer
    (data/processed/tokenizer.json) sem acionar o pipeline de treinamento.
    """

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        tokenizer_path: Path | str = DEFAULT_TOKENIZER_PATH,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model_path = Path(model_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.device = torch.device(device)

        self._load_tokenizer()
        self._load_model()
        self._setup_token_indices()

    def _load_tokenizer(self) -> None:
        """Carrega e valida o tokenizer a partir do JSON serializado."""
        if not self.tokenizer_path.exists():
            raise FileNotFoundError(
                f"Arquivo do tokenizer nao encontrado em: {self.tokenizer_path}"
            )
        self.tokenizer = NameTokenizer.load(self.tokenizer_path)

    def _load_model(self) -> None:
        """
        Carrega o checkpoint com pesos salvos e reconstroi a arquitetura
        utilizando estritamente as configuracoes registradas.
        """
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Checkpoint do modelo nao encontrado em: {self.model_path}"
            )

        checkpoint = torch.load(
            self.model_path,
            map_location=self.device,
            weights_only=True,
        )

        model_config = checkpoint.get("model_config", {})
        vocab_size = checkpoint.get("vocab_size", self.tokenizer.vocab_size)

        if vocab_size != self.tokenizer.vocab_size:
            raise ValueError(
                f"Incompatibilidade de vocabulario: checkpoint possui {vocab_size} tokens, "
                f"mas tokenizer possui {self.tokenizer.vocab_size}."
            )

        self.model = ConditionalTransformer(
            vocab_size=vocab_size,
            d_model=model_config.get("d_model", 32),
            n_heads=model_config.get("n_heads", 4),
            n_layers=model_config.get("n_layers", 2),
            context_length=model_config.get("context_length", 32),
            dropout=model_config.get("dropout", 0.1),
        )

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.checkpoint_epoch = checkpoint.get("epoch", None)
        self.checkpoint_seed = checkpoint.get("seed", None)

    def _setup_token_indices(self) -> None:
        """Configura os IDs dos tokens especiais e caracteres permitidos."""
        self.bos_id = self.tokenizer.stoi[BOS_TOKEN]
        self.eos_id = self.tokenizer.stoi[EOS_TOKEN]
        self.pad_id = self.tokenizer.stoi[PAD_TOKEN]
        self.unk_id = self.tokenizer.stoi[UNK_TOKEN]

        # Tokens permitidos para amostragem durante a geracao:
        # apenas os caracteres validos e o token de parada EOS
        self.character_ids = [
            self.tokenizer.stoi[char]
            for char in sorted(self.tokenizer.char_tokens)
        ]
        self.allowed_token_ids = self.character_ids + [self.eos_id]

    @torch.inference_mode()
    def _sample_single_name(
        self,
        condition_id: int,
        temperature: float,
        top_k: int,
        max_new_tokens: int,
        min_chars: int = 2,
    ) -> str:
        """
        Amostra um unico nome via inferencia autorregressiva com batch=1.
        Garante que geracoes com menos de min_chars caracteres nao sejam aceitas.
        """
        prompt = torch.tensor(
            [[self.bos_id, condition_id]],
            dtype=torch.long,
            device=self.device,
        )

        idx = prompt

        for step in range(max_new_tokens):
            # Manter contexto dentro do limite de context_length preservando BOS + Condicao
            if idx.size(1) > self.model.context_length:
                recent = idx[:, -(self.model.context_length - 2):]
                idx_cond = torch.cat([idx[:, :2], recent], dim=1)
            else:
                idx_cond = idx

            logits = self.model(idx_cond)
            next_token_logits = logits[:, -1, :]

            candidate_ids = torch.tensor(
                self.allowed_token_ids,
                dtype=torch.long,
                device=self.device,
            )

            # Extrai logits apenas dos tokens permitidos
            candidate_logits = next_token_logits[:, candidate_ids] / temperature

            # Se ainda nao gerou o minimo de caracteres, mascara o token EOS para evitar saida vazia
            chars_generated = idx.size(1) - 2
            if chars_generated < min_chars:
                eos_mask_idx = (candidate_ids == self.eos_id)
                candidate_logits[:, eos_mask_idx] = -1e9

            # Filtro top-k
            if 0 < top_k < len(self.allowed_token_ids):
                values, indices = torch.topk(
                    candidate_logits,
                    k=top_k,
                    dim=-1,
                )
                candidate_logits = values
                candidate_ids = candidate_ids[indices[0]]

            probabilities = F.softmax(candidate_logits, dim=-1)

            selected_idx = torch.multinomial(probabilities, num_samples=1)
            next_token = candidate_ids[selected_idx]

            idx = torch.cat([idx, next_token], dim=1)

            if next_token.item() == self.eos_id:
                break

        name = self.tokenizer.decode(idx[0].tolist())
        return name.strip()

    def generate(
        self,
        condition: str | tuple[str, str],
        num_names: int = 5,
        temperature: float = 0.8,
        top_k: int = 8,
        max_new_tokens: int = 20,
        min_chars: int = 2,
        seed: int | None = None,
        max_retries_per_name: int = 5,
    ) -> list[str]:
        """
        Gera uma lista de nomes condicionados para a categoria informada.

        Parametros:
            condition: categoria desejada (ex: 'biblico|masculino' ou ('brasileiro', 'popular'))
            num_names: quantidade de nomes a gerar (>= 1)
            temperature: controle de aleatoriedade (> 0)
            top_k: corte dos k tokens mais provaveis (>= 1)
            max_new_tokens: limite maximo de caracteres gerados
            min_chars: quantidade minima de caracteres no nome gerado
            seed: semente opcional para reprodutibilidade
            max_retries_per_name: tentativas caso uma geracao resulte vazia

        Retorno:
            Lista de nomes gerados em formato string.
        """
        if num_names < 1:
            raise ValueError("num_names deve ser pelo menos 1.")
        if temperature <= 0:
            raise ValueError("temperature deve ser maior que zero.")
        if top_k < 1:
            raise ValueError("top_k deve ser pelo menos 1.")

        theme, profile = normalize_condition(condition)
        condition_token = CONDITION_TOKENS.get((theme, profile))

        if condition_token is None:
            raise ValueError(f"Condicao nao mapeada: {theme} | {profile}")

        condition_id = self.tokenizer.stoi[condition_token]

        if seed is not None:
            torch.manual_seed(seed)

        results: list[str] = []

        for _ in range(num_names):
            name = ""
            for attempt in range(max_retries_per_name):
                candidate = self._sample_single_name(
                    condition_id=condition_id,
                    temperature=temperature,
                    top_k=top_k,
                    max_new_tokens=max_new_tokens,
                    min_chars=min_chars,
                )
                if len(candidate) >= min_chars:
                    name = candidate
                    break

            # Se ainda assim estiver vazio, faz fallback de uma tentativa sem restricoes
            if not name:
                name = candidate

            results.append(name)

        return results

    def get_supported_conditions(self) -> list[str]:
        """Retorna as condicoes suportadas no formato canonico theme|profile."""
        return [f"{t}|{p}" for (t, p) in CONDITION_TOKENS.keys()]


# ============================================================
# 4. INTERFACE DE LINHA DE COMANDO (CLI)
# ============================================================

def parse_args(args: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inferencia independente para geracao de nomes com MiniGPT Transformer."
    )
    parser.add_argument(
        "--condition",
        "-c",
        type=str,
        default="brasileiro|popular",
        help="Categoria de geracao (ex: biblico|masculino, brasileiro|popular).",
    )
    parser.add_argument(
        "--num-names",
        "-n",
        type=int,
        default=5,
        help="Quantidade de nomes a serem gerados.",
    )
    parser.add_argument(
        "--temperature",
        "-t",
        type=float,
        default=0.8,
        help="Temperatura de amostragem (default: 0.8).",
    )
    parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=8,
        help="Filtro top-k de amostragem (default: 8).",
    )
    parser.add_argument(
        "--seed",
        "-s",
        type=int,
        default=None,
        help="Semente aleatoria opcional para reprodutibilidade.",
    )
    parser.add_argument(
        "--list-conditions",
        action="store_true",
        help="Lista todas as condicoes disponiveis e encerra.",
    )
    return parser.parse_args(args)


def main() -> None:
    args = parse_args()

    generator = NameGenerator()

    if args.list_conditions:
        print("Condicoes disponiveis:")
        for cond in generator.get_supported_conditions():
            print(f"  - {cond}")
        return

    print("=" * 60)
    print("GERADOR CONDICIONAL DE NOMES — INFERENCIA INDEPENDENTE")
    print("=" * 60)
    print(f"Checkpoint carregado: {generator.model_path} (Epoca {generator.checkpoint_epoch})")
    print(f"Dispositivo: {generator.device}")
    print(f"Condicao: {args.condition}")
    print(f"Parametros: temperatura={args.temperature}, top_k={args.top_k}, seed={args.seed}")
    print("-" * 60)

    names = generator.generate(
        condition=args.condition,
        num_names=args.num_names,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
    )

    print(f"Nomes gerados ({len(names)}):")
    for idx, name in enumerate(names, 1):
        print(f"  {idx}. {name}")
    print("=" * 60)


if __name__ == "__main__":
    main()
