from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from tokenizer import NameTokenizer


# ============================================================
# 1. CONFIGURACOES
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "curated"
TOKENIZER_FILE = ROOT_DIR / "data" / "processed" / "tokenizer.json"

CONTEXT_LENGTH = 32
BATCH_SIZE = 128
SEED = 42

TRAIN_FILE = DATA_DIR / "names_train.parquet"
VALIDATION_FILE = DATA_DIR / "names_validation.parquet"
TEST_FILE = DATA_DIR / "names_test.parquet"


# ============================================================
# 2. DATASET
# ============================================================

class NamesDataset(Dataset):
    """
    Dataset de nomes condicionados.

    Cada exemplo possui:
    - tema
    - perfil
    - nome

    A sequência e os alvos são criados para
    treinamento autorregressivo.
    """

    def __init__(
        self,
        file_path: Path,
        tokenizer: NameTokenizer,
    ) -> None:

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        self.tokenizer = tokenizer
        self.pad_id = tokenizer.stoi["<pad>"]

        df = pd.read_parquet(file_path)

        required_columns = {
            "theme",
            "profile",
            "name",
        }

        missing_columns = required_columns - set(df.columns)

        if missing_columns:
            raise ValueError(
                f"Colunas ausentes: {missing_columns}"
            )

        self.samples = []

        for row in df.itertuples(index=False):

            name = row.name
            theme = row.theme
            profile = row.profile

            # Verifica se todos os caracteres existem
            # no vocabulario criado com o treino.
            unknown_chars = (
                set(name) - tokenizer.char_tokens
            )

            if unknown_chars:
                raise ValueError(
                    f"Caracteres desconhecidos em {name}: "
                    f"{unknown_chars}"
                )

            # Sequencia completa:
            # BOS + CONDICAO + NOME + EOS
            token_ids = tokenizer.encode(
                name=name,
                theme=theme,
                profile=profile,
            )

            if len(token_ids) > CONTEXT_LENGTH:
                raise ValueError(
                    f"Sequencia maior que o contexto: {name}"
                )

            # X recebe todos os tokens, exceto o ultimo.
            input_ids = token_ids[:-1]

            # Y recebe todos os tokens, exceto o primeiro.
            target_ids = token_ids[1:]

            # Nao treinamos a previsao da condicao.
            target_ids[0] = self.pad_id

            self.samples.append(
                (
                    torch.tensor(input_ids, dtype=torch.long),
                    torch.tensor(target_ids, dtype=torch.long),
                )
            )

        if not self.samples:
            raise ValueError("Dataset vazio.")

        print(
            f"Dataset carregado: {file_path.name} | "
            f"{len(self.samples)} exemplos"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self,
        index: int
    ) -> tuple[torch.Tensor, torch.Tensor]:

        return self.samples[index]


# ============================================================
# 3. COLLATE FUNCTION
# ============================================================

def collate_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Organiza exemplos de comprimentos diferentes
    em dois tensores com dimensoes iguais.

    O preenchimento acontece a direita.
    """

    batch_size = len(batch)

    max_length = max(
        len(input_ids)
        for input_ids, _ in batch
    )

    X = torch.full(
        (batch_size, max_length),
        pad_id,
        dtype=torch.long,
    )

    Y = torch.full(
        (batch_size, max_length),
        pad_id,
        dtype=torch.long,
    )

    for index, (input_ids, target_ids) in enumerate(batch):

        length = len(input_ids)

        X[index, :length] = input_ids
        Y[index, :length] = target_ids

    return X, Y


# ============================================================
# 4. CRIACAO DOS DATALOADERS
# ============================================================

def create_dataloaders():

    print("\n===== CARREGANDO TOKENIZER =====")

    tokenizer = NameTokenizer.load(TOKENIZER_FILE)

    print("Vocabulario:", tokenizer.vocab_size)

    print("\n===== CARREGANDO DATASETS =====")

    train_dataset = NamesDataset(
        TRAIN_FILE,
        tokenizer,
    )

    validation_dataset = NamesDataset(
        VALIDATION_FILE,
        tokenizer,
    )

    test_dataset = NamesDataset(
        TEST_FILE,
        tokenizer,
    )

    # Gerador reproduzivel para o embaralhamento.
    generator = torch.Generator()
    generator.manual_seed(SEED)

    pad_id = tokenizer.stoi["<pad>"]

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
        collate_fn=lambda batch: collate_batch(batch, pad_id),
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda batch: collate_batch(batch, pad_id),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda batch: collate_batch(batch, pad_id),
    )

    return (
        train_loader,
        validation_loader,
        test_loader,
        tokenizer,
    )


# ============================================================
# 5. TESTE DOS LOTES
# ============================================================

def main() -> None:

    print("=" * 55)
    print("GERADOR CONDICIONAL DE NOMES")
    print("PREPARACAO DOS TENSORES PYTORCH")
    print("=" * 55)

    (
        train_loader,
        validation_loader,
        test_loader,
        tokenizer,
    ) = create_dataloaders()

    print("\n===== DIMENSOES DOS DATALOADERS =====")

    print("Batches de treino:", len(train_loader))
    print("Batches de validacao:", len(validation_loader))
    print("Batches de teste:", len(test_loader))

    # Obtém o primeiro lote de treinamento.
    X, Y = next(iter(train_loader))

    print("\n===== PRIMEIRO BATCH =====")

    print("X.shape:", tuple(X.shape))
    print("Y.shape:", tuple(Y.shape))

    print("\nEntrada X:")
    print(X[0].tolist())

    print("\nAlvo Y:")
    print(Y[0].tolist())

    print("\nEntrada decodificada:")
    print(tokenizer.decode(X[0].tolist()))

    print("\nAlvo decodificado:")
    print(tokenizer.decode(Y[0].tolist()))

    # Conta quantos alvos realmente participam da loss.
    pad_id = tokenizer.stoi["<pad>"]

    valid_targets = (Y != pad_id).sum().item()

    print("\nTokens utilizados na loss:", valid_targets)

    # Verifica tipos e dimensoes.
    assert X.dtype == torch.long
    assert Y.dtype == torch.long
    assert X.shape == Y.shape
    assert X.ndim == 2

    print("\nTipos:")
    print("X:", X.dtype)
    print("Y:", Y.dtype)

    print("\nDimensoes verificadas com sucesso!")

    print("\nDataset e DataLoaders preparados!")


if __name__ == "__main__":
    main()

