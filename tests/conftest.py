from __future__ import annotations

from pathlib import Path
import sys
import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.tokenizer import NameTokenizer
from src.models.inference import NameGenerator


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT_DIR


@pytest.fixture(scope="session")
def tokenizer_path(project_root) -> Path:
    return project_root / "data" / "processed" / "tokenizer.json"


@pytest.fixture(scope="session")
def model_path(project_root) -> Path:
    return project_root / "models" / "transformer_best.pt"


@pytest.fixture(scope="session")
def shared_tokenizer(tokenizer_path) -> NameTokenizer:
    return NameTokenizer.load(tokenizer_path)


@pytest.fixture(scope="session")
def shared_generator(model_path, tokenizer_path) -> NameGenerator:
    return NameGenerator(
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        device="cpu",
    )
