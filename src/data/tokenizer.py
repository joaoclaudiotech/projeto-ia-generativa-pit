from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pandas as pd


# ============================================================
# 1. CONFIGURACOES
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

TRAIN_FILE = ROOT_DIR / "data" / "curated" / "names_train.parquet"
VALIDATION_FILE = ROOT_DIR / "data" / "curated" / "names_validation.parquet"
TEST_FILE = ROOT_DIR / "data" / "curated" / "names_test.parquet"

TOKENIZER_FILE = ROOT_DIR / "data" / "processed" / "tokenizer.json"

CONTEXT_LENGTH = 32

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"

SPECIAL_TOKENS = [
    PAD_TOKEN,
    UNK_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    "<biblico_masculino>",
    "<biblico_feminino>",
    "<brasileiro_popular>",
    "<brasileiro_intermediario>",
    "<brasileiro_menos_comum>",
]

CONDITION_TOKENS = {
    ("biblico", "masculino"): "<biblico_masculino>",
    ("biblico", "feminino"): "<biblico_feminino>",
    ("brasileiro", "popular"): "<brasileiro_popular>",
    ("brasileiro", "intermediario"): "<brasileiro_intermediario>",
    ("brasileiro", "menos_comum"): "<brasileiro_menos_comum>",
}


# ============================================================
# 2. NORMALIZACAO
# ============================================================

def normalize_name(value: str) -> str:
    """
    Aplica a mesma normalizacao usada no processamento
    dos dados.
    """

    name = unicodedata.normalize("NFC", str(value))
    name = " ".join(name.strip().split())

    return name.casefold()


# ============================================================
# 3. CLASSE TOKENIZER
# ============================================================

class NameTokenizer:
    """
    Converte nomes condicionados em sequencias de IDs.

    Exemplo:

    <bos> <biblico_feminino> a b i g a i l <eos>

    Cada caractere representa um token individual.
    """

    def __init__(self, vocabulary: list[str]):

        if vocabulary[:len(SPECIAL_TOKENS)] != SPECIAL_TOKENS:
            raise ValueError("Tokens especiais em ordem incorreta.")

        if len(vocabulary) != len(set(vocabulary)):
            raise ValueError("Existem tokens duplicados.")

        self.itos = list(vocabulary)

        self.stoi = {
            token: idx
            for idx, token in enumerate(self.itos)
        }

        self.char_tokens = set(
            self.itos[len(SPECIAL_TOKENS):]
        )

        self.vocab_size = len(self.itos)

    # --------------------------------------------------------
    # CONSTRUCAO DO VOCABULARIO
    # --------------------------------------------------------

    @classmethod
    def from_training_names(
        cls,
        names: list[str]
    ) -> NameTokenizer:

        characters = set()

        for name in names:

            normalized = normalize_name(name)

            if not normalized:
                continue

            characters.update(normalized)

        if not characters:
            raise ValueError("O conjunto de treinamento esta vazio.")

        # Ordenacao deterministica.
        sorted_characters = sorted(characters)

        vocabulary = SPECIAL_TOKENS + sorted_characters

        return cls(vocabulary)

    # --------------------------------------------------------
    # CODIFICACAO
    # --------------------------------------------------------

    def encode(
        self,
        name: str,
        theme: str,
        profile: str,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> list[int]:

        normalized = normalize_name(name)

        if not normalized:
            raise ValueError("Nao e permitido codificar nome vazio.")

        condition = CONDITION_TOKENS.get(
            (theme, profile)
        )

        if condition is None:
            raise ValueError(
                f"Condicao desconhecida: {theme} | {profile}"
            )

        tokens = [condition]

        tokens.extend(list(normalized))

        # Adiciona o inicio da sequencia.
        if add_bos:
            tokens.insert(0, BOS_TOKEN)

        # Adiciona o fim da sequencia.
        if add_eos:
            tokens.append(EOS_TOKEN)

        # Converte tokens em IDs numericos.
        ids = [
            self.stoi.get(token, self.stoi[UNK_TOKEN])
            for token in tokens
        ]

        return ids

    # --------------------------------------------------------
    # DECODIFICACAO
    # --------------------------------------------------------

    def decode(self, ids: list[int]) -> str:
        """
        Reconstrui o nome a partir dos IDs.

        Os tokens especiais de controle sao ignorados.
        """

        ignored_tokens = {
            PAD_TOKEN,
            BOS_TOKEN,
            EOS_TOKEN,
            *CONDITION_TOKENS.values(),
        }

        characters = []

        for token_id in ids:

            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError(
                    f"ID fora do vocabulario: {token_id}"
                )

            token = self.itos[token_id]

            if token == UNK_TOKEN:
                characters.append("\uFFFD")

            elif token not in ignored_tokens:
                characters.append(token)

        return "".join(characters)

    # --------------------------------------------------------
    # SALVAMENTO
    # --------------------------------------------------------

    def save(self, path: Path) -> None:

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        data = {
            "version": 1,
            "context_length": CONTEXT_LENGTH,
            "special_tokens": SPECIAL_TOKENS,
            "vocabulary": self.itos,
            "vocab_size": self.vocab_size,
        }

        with open(path, "w", encoding="utf-8") as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=4
            )

    # --------------------------------------------------------
    # CARREGAMENTO
    # --------------------------------------------------------

    @classmethod
    def load(cls, path: Path) -> NameTokenizer:

        if not path.exists():
            raise FileNotFoundError(path)

        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        tokenizer = cls(data["vocabulary"])

        if tokenizer.vocab_size != data["vocab_size"]:
            raise ValueError("Tamanho do vocabulario inconsistente.")

        return tokenizer


# ============================================================
# 4. EXECUCAO E TESTES
# ============================================================

def main() -> None:

    print("=" * 55)
    print("GERADOR CONDICIONAL DE NOMES")
    print("CONSTRUCAO DO TOKENIZER")
    print("=" * 55)

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(TRAIN_FILE)

    # IMPORTANTE:
    # O vocabulario sera construido exclusivamente com treino.
    train = pd.read_parquet(TRAIN_FILE)

    tokenizer = NameTokenizer.from_training_names(
        train["name"].tolist()
    )

    print("\n===== VOCABULARIO =====")
    print("Tokens especiais:", len(SPECIAL_TOKENS))
    print("Caracteres:", len(tokenizer.char_tokens))
    print("Tamanho total:", tokenizer.vocab_size)

    print("\nAlfabeto:")
    print(sorted(tokenizer.char_tokens))

    print("\n===== TESTES DE CODIFICACAO =====")

    conditions = [
        ("biblico", "feminino"),
        ("biblico", "masculino"),
        ("brasileiro", "popular"),
        ("brasileiro", "intermediario"),
        ("brasileiro", "menos_comum"),
    ]

    for theme, profile in conditions:

        example = train[
            (train["theme"] == theme)
            & (train["profile"] == profile)
        ].iloc[0]

        name = example["name"]

        ids = tokenizer.encode(
            name=name,
            theme=theme,
            profile=profile,
        )

        reconstructed = tokenizer.decode(ids)

        print(f"\nCondicao: {theme} | {profile}")
        print("Nome original:", name)
        print("IDs:", ids)
        print("Nome reconstruido:", reconstructed)
        print("Comprimento da sequencia:", len(ids))

        assert reconstructed == normalize_name(name)

        assert len(ids) <= CONTEXT_LENGTH

    # --------------------------------------------------------
    # Verifica caracteres desconhecidos sem usar esses
    # conjuntos para construir o vocabulario.
    # --------------------------------------------------------

    print("\n===== VALIDACAO DE CARACTERES =====")

    for split, path in [
        ("validation", VALIDATION_FILE),
        ("test", TEST_FILE),
    ]:

        df = pd.read_parquet(path)

        characters = set(
            "".join(df["name"].astype(str).tolist())
        )

        unknown = characters - tokenizer.char_tokens

        print(f"{split}: {sorted(unknown)}")

        if unknown:
            raise ValueError(
                f"Caracteres desconhecidos encontrados em {split}."
            )

    # --------------------------------------------------------
    # Verificacao do comprimento das sequencias de treino.
    # --------------------------------------------------------

    max_name_length = int(
        train["name"].astype(str).str.len().max()
    )

    max_sequence_length = max_name_length + 3

    print("\n===== CONTEXTO =====")
    print("Maior nome:", max_name_length)
    print("Maior sequencia:", max_sequence_length)
    print("Contexto planejado:", CONTEXT_LENGTH)

    if max_sequence_length > CONTEXT_LENGTH:
        raise ValueError(
            "Existem sequencias maiores que o contexto."
        )

    # --------------------------------------------------------
    # Salva o tokenizer.
    # --------------------------------------------------------

    tokenizer.save(TOKENIZER_FILE)

    # Testa o carregamento.
    loaded_tokenizer = NameTokenizer.load(TOKENIZER_FILE)

    assert loaded_tokenizer.vocab_size == tokenizer.vocab_size
    assert loaded_tokenizer.itos == tokenizer.itos

    print("\n===== ARTEFATO SALVO =====")
    print(TOKENIZER_FILE)
    print("Tamanho do vocabulario:", loaded_tokenizer.vocab_size)

    print("\nTokenizer construido e validado com sucesso!")


if __name__ == "__main__":
    main()
