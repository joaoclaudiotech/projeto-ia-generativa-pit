from __future__ import annotations

import pytest
import httpx

from src.api.main import app, lifespan


@pytest.fixture
async def api_client():
    """Fixture assincrona para testes da API com transporte ASGI."""
    async with lifespan(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


@pytest.mark.asyncio
async def test_api_health_endpoint(api_client: httpx.AsyncClient):
    """Verifica resposta de sucesso e metadados no endpoint GET /health."""
    response = await api_client.get("/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["checkpoint_epoch"] == 12
    assert data["device"] == "cpu"
    assert data["vocab_size"] == 36
    assert len(data["supported_conditions"]) == 5
    assert "timestamp" in data


@pytest.mark.asyncio
async def test_api_generate_valid(api_client: httpx.AsyncClient):
    """Verifica geracao bem-sucedida via POST /generate."""
    payload = {
        "condition": "brasileiro|popular",
        "num_names": 3,
        "temperature": 0.8,
        "top_k": 8,
        "seed": 42,
    }
    response = await api_client.post("/generate", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert data["count"] == 3
    assert len(data["names"]) == 3
    assert data["condition"] == "brasileiro|popular"
    assert data["theme"] == "brasileiro"
    assert data["profile"] == "popular"
    assert "elapsed_ms" in data["parameters"]


@pytest.mark.asyncio
async def test_api_generate_alternative_condition_format(api_client: httpx.AsyncClient):
    """Verifica se condicoes com underscore ou espaco sao normalizadas corretamente."""
    payload = {
        "condition": "biblico_masculino",
        "num_names": 2,
        "seed": 42,
    }
    response = await api_client.post("/generate", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert data["condition"] == "biblico|masculino"
    assert len(data["names"]) == 2


@pytest.mark.asyncio
async def test_api_generate_invalid_condition_400(api_client: httpx.AsyncClient):
    """Verifica se condicao invalida retorna HTTP 400 Bad Request."""
    payload = {
        "condition": "condicao_totalmente_invalida",
        "num_names": 2,
    }
    response = await api_client.post("/generate", json=payload)
    assert response.status_code == 400
    assert "Condicao desconhecida" in response.json()["detail"]


@pytest.mark.asyncio
async def test_api_generate_invalid_params_422(api_client: httpx.AsyncClient):
    """Verifica se parametros fora dos limites disparam validacao Pydantic (HTTP 422)."""
    # num_names menor que 1
    resp_names = await api_client.post("/generate", json={"condition": "brasileiro|popular", "num_names": 0})
    assert resp_names.status_code == 422

    # temperature negativa ou zero
    resp_temp = await api_client.post("/generate", json={"condition": "brasileiro|popular", "temperature": -0.1})
    assert resp_temp.status_code == 422

    # top_k menor que 1
    resp_topk = await api_client.post("/generate", json={"condition": "brasileiro|popular", "top_k": 0})
    assert resp_topk.status_code == 422


@pytest.mark.asyncio
async def test_api_docs_availability(api_client: httpx.AsyncClient):
    """Verifica se as rotas de documentacao Swagger e OpenAPI estao operacionais."""
    resp_docs = await api_client.get("/docs")
    assert resp_docs.status_code == 200

    resp_openapi = await api_client.get("/openapi.json")
    assert resp_openapi.status_code == 200
    openapi_data = resp_openapi.json()
    assert "paths" in openapi_data
    assert "/health" in openapi_data["paths"]
    assert "/generate" in openapi_data["paths"]


@pytest.mark.asyncio
async def test_api_root_serves_web_ui(api_client: httpx.AsyncClient):
    """Verifica se a rota raiz (/) serve a interface web HTML com sucesso."""
    resp_ui = await api_client.get("/")
    assert resp_ui.status_code == 200
    assert "text/html" in resp_ui.headers["content-type"]
    assert "Gerador Condicional de Nomes" in resp_ui.text
    assert "MiniGPT" in resp_ui.text

