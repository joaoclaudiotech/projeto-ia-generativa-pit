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


# Checkpoint oficial da entrega (ver reports/model_selection_decision.md).
OFFICIAL_CHECKPOINT = ROOT_DIR / "models" / "experiments_v2" / "transformer_lr_1e-3_v2.pt"
OFFICIAL_CHECKPOINT_SHA256 = (
    "b08406b01f6bf3c5dbbae6d28c4e770db092a08111cc9f987212c12a3c80a853"
)

# Checkpoint historico (Transformer original, LR 3e-4). Mantido apenas para
# testes de compatibilidade; nao e o modelo usado pela API.
HISTORICAL_CHECKPOINT = ROOT_DIR / "models" / "transformer_best.pt"


@pytest.fixture(scope="session")
def model_path() -> Path:
    """Checkpoint oficial, o mesmo carregado pela API."""
    return OFFICIAL_CHECKPOINT


@pytest.fixture(scope="session")
def historical_model_path() -> Path:
    return HISTORICAL_CHECKPOINT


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
