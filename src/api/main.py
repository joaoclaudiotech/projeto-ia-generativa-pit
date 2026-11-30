from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import logging
from pathlib import Path
import sys
import time
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from pydantic import BaseModel, Field

# ============================================================
# 1. RESOLUCAO DE CAMINHOS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.inference import (
    NameGenerator,
    normalize_condition,
    CANONICAL_CONDITIONS,
)

# ============================================================
# 2. CONFIGURACAO DE LOGS
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("api")

# Variavel global para manter a instancia unica do gerador
generator_instance: Optional[NameGenerator] = None


# ============================================================
# 3. CICLO DE VIDA (LIFESPAN)
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Carrega o modelo e o tokenizer uma unica vez na inicializacao.
    Nenhum processo de treinamento e executado.
    """
    global generator_instance
    logger.info("Iniciando aplicacao e carregando modelo de inferencia...")
    start_time = time.perf_counter()

    try:
        generator_instance = NameGenerator()
        elapsed = time.perf_counter() - start_time
        logger.info(
            "Modelo carregado com sucesso em %.2f segundos. Checkpoint epoca %s.",
            elapsed,
            generator_instance.checkpoint_epoch,
        )
    except Exception as exc:
        logger.critical("Falha ao inicializar gerador de nomes: %s", exc)
        raise exc

    yield

    logger.info("Encerrando aplicacao.")
    generator_instance = None


# ============================================================
# 4. APLICACAO FASTAPI
# ============================================================

app = FastAPI(
    title="Gerador Condicional de Nomes — API",
    description=(
        "API REST para inferência do MiniGPT causal (Transformer de 28.836 parâmetros) "
        "treinado do zero para geração de nomes personalizados por tema e perfil. "
        "Projeto acadêmico integrador — Faculdade PIT."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


# ============================================================
# 5. SCHEMAS PYDANTIC (VALIDACAO DE ENTRADA E SAIDA)
# ============================================================

class GenerateRequest(BaseModel):
    condition: str = Field(
        ...,
        description="Categoria de perfil/tema (ex: 'brasileiro|popular', 'biblico|masculino').",
        examples=["brasileiro|popular", "biblico|feminino"],
    )
    num_names: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Quantidade de nomes a serem gerados (entre 1 e 50).",
    )
    temperature: float = Field(
        default=0.8,
        gt=0.0,
        le=2.0,
        description="Temperatura de amostragem (maior que 0 e menor ou igual a 2.0).",
    )
    top_k: int = Field(
        default=8,
        ge=1,
        le=36,
        description="Filtro top-k de tokens mais prováveis (entre 1 e 36).",
    )
    seed: Optional[int] = Field(
        default=None,
        description="Semente aleatória opcional para amostragem reprodutível.",
    )


class GenerateResponse(BaseModel):
    condition: str
    theme: str
    profile: str
    names: list[str]
    count: int
    parameters: dict[str, Any]
    generated_at: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    checkpoint_epoch: Optional[int]
    device: str
    vocab_size: int
    supported_conditions: list[str]
    timestamp: str


# ============================================================
# 6. ENDPOINTS
# ============================================================

@app.get(
    "/",
    response_class=HTMLResponse,
    summary="Interface Web do Gerador de Nomes",
    tags=["Interface"],
)
async def serve_ui() -> FileResponse:
    """
    Serve a interface web responsiva do Gerador Condicional de Nomes.
    """
    if not INDEX_HTML.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Arquivo da interface index.html não encontrado.",
        )
    return FileResponse(INDEX_HTML, media_type="text/html")


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Verificação de integridade e prontidão da API",
    tags=["Saúde"],
)
async def health_check() -> HealthResponse:
    """
    Retorna o estado operacional da API e os metadados do modelo carregado.
    """
    if generator_instance is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Modelo ainda não foi carregado ou está indisponível.",
        )

    return HealthResponse(
        status="healthy",
        model_loaded=True,
        checkpoint_epoch=generator_instance.checkpoint_epoch,
        device=str(generator_instance.device),
        vocab_size=generator_instance.tokenizer.vocab_size,
        supported_conditions=generator_instance.get_supported_conditions(),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@app.post(
    "/generate",
    response_model=GenerateResponse,
    summary="Geração condicional de nomes",
    tags=["Geração"],
)
async def generate_names(request: GenerateRequest) -> GenerateResponse:
    """
    Gera uma lista de nomes condicionados a partir do modelo Transformer treinado.
    """
    if generator_instance is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Serviço de geração não inicializado.",
        )

    # Validacao e normalizacao da condicao
    try:
        theme, profile = normalize_condition(request.condition)
        canonical_condition = f"{theme}|{profile}"
    except (ValueError, TypeError) as exc:
        logger.warning("Requisicao rejeitada por condicao invalida: %s", request.condition)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )

    start_time = time.perf_counter()

    try:
        names = generator_instance.generate(
            condition=(theme, profile),
            num_names=request.num_names,
            temperature=request.temperature,
            top_k=request.top_k,
            seed=request.seed,
        )
    except Exception as exc:
        logger.error("Erro durante a geracao de nomes: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erro interno durante a geração de sequências pelo modelo.",
        )

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    logger.info(
        "Gerados %d nomes para condicao '%s' em %.1f ms (temp=%.2f, top_k=%d).",
        len(names),
        canonical_condition,
        elapsed_ms,
        request.temperature,
        request.top_k,
    )

    return GenerateResponse(
        condition=canonical_condition,
        theme=theme,
        profile=profile,
        names=names,
        count=len(names),
        parameters={
            "temperature": request.temperature,
            "top_k": request.top_k,
            "seed": request.seed,
            "elapsed_ms": round(elapsed_ms, 2),
        },
        generated_at=datetime.now(timezone.utc).isoformat(),
    )


# ============================================================
# 7. EXECUCAO DIRETA VIA PYTHON
# ============================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="127.0.0.1", port=8000, reload=False)
