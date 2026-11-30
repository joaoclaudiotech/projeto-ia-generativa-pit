from __future__ import annotations

from pathlib import Path
import pandas as pd
import pytest


def test_dataset_files_exist(project_root: Path):
    """Verifica se os arquivos essenciais de dados nas camadas processed e curated existem."""
    curated_dir = project_root / "data" / "curated"
    processed_dir = project_root / "data" / "processed"

    expected_files = [
        processed_dir / "names_processed.parquet",
        processed_dir / "names_processed.csv",
        curated_dir / "names_train.parquet",
        curated_dir / "names_train.csv",
        curated_dir / "names_validation.parquet",
        curated_dir / "names_validation.csv",
        curated_dir / "names_test.parquet",
        curated_dir / "names_test.csv",
    ]

    for file_path in expected_files:
        assert file_path.exists(), f"Arquivo nao encontrado: {file_path}"
        assert file_path.stat().st_size > 0, f"Arquivo vazio: {file_path}"


def test_dataset_schema_and_types(project_root: Path):
    """Verifica se o esquema e as colunas obrigatorias estao corretos."""
    train_path = project_root / "data" / "curated" / "names_train.parquet"
    df = pd.read_parquet(train_path)

    expected_columns = {"theme", "profile", "name", "source", "split"}
    assert expected_columns.issubset(set(df.columns)), f"Colunas esperadas ausentes em {df.columns}"

    assert not df["name"].isna().any(), "Existem nomes nulos no conjunto de treino"
    assert not (df["name"] == "").any(), "Existem nomes vazios no conjunto de treino"


def test_split_integrity_and_proportions(project_root: Path):
    """Valida as quantidades e proporcoes esperadas dos splits (aproximadamente 80/10/10)."""
    curated_dir = project_root / "data" / "curated"

    train_df = pd.read_parquet(curated_dir / "names_train.parquet", columns=["split"])
    val_df = pd.read_parquet(curated_dir / "names_validation.parquet", columns=["split"])
    test_df = pd.read_parquet(curated_dir / "names_test.parquet", columns=["split"])

    n_train = len(train_df)
    n_val = len(val_df)
    n_test = len(test_df)
    total = n_train + n_val + n_test

    assert n_train == 104044
    assert n_val == 13108
    assert n_test == 13102
    assert total == 130254

    # Proporcao de treino entre 78% e 82%
    assert 0.78 <= (n_train / total) <= 0.82
    # Proporcao de validacao entre 9% e 11%
    assert 0.09 <= (n_val / total) <= 0.11
    # Proporcao de teste entre 9% e 11%
    assert 0.09 <= (n_test / total) <= 0.11


def test_no_data_leakage_between_splits(project_root: Path):
    """Garante ausencia estrita de vazamento de nomes entre treino, validacao e teste."""
    curated_dir = project_root / "data" / "curated"

    train_names = set(pd.read_parquet(curated_dir / "names_train.parquet", columns=["name"])["name"])
    val_names = set(pd.read_parquet(curated_dir / "names_validation.parquet", columns=["name"])["name"])
    test_names = set(pd.read_parquet(curated_dir / "names_test.parquet", columns=["name"])["name"])

    train_val_overlap = train_names.intersection(val_names)
    train_test_overlap = train_names.intersection(test_names)
    val_test_overlap = val_names.intersection(test_names)

    assert len(train_val_overlap) == 0, f"Vazamento detectado entre treino e validacao: {list(train_val_overlap)[:5]}"
    assert len(train_test_overlap) == 0, f"Vazamento detectado entre treino e teste: {list(train_test_overlap)[:5]}"
    assert len(val_test_overlap) == 0, f"Vazamento detectado entre validacao e teste: {list(val_test_overlap)[:5]}"
