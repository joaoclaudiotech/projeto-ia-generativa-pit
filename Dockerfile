# API de inferência do Gerador Condicional de Nomes (Transformer oficial v2).
# Somente inferência: nenhum treino ocorre no build ou na inicialização.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# torch na variante CPU (evita as bibliotecas CUDA), na mesma versão de
# requirements.txt; as demais dependências vêm de requirements-api.txt.
COPY requirements-api.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
    && pip install -r requirements-api.txt

# Usuário sem privilégios de root
RUN useradd --create-home --uid 1000 appuser

# Apenas os arquivos necessários à inferência
COPY --chown=appuser:appuser src/api/ src/api/
COPY --chown=appuser:appuser src/models/ src/models/
COPY --chown=appuser:appuser src/data/tokenizer.py src/data/tokenizer.py
COPY --chown=appuser:appuser data/processed/tokenizer.json data/processed/tokenizer.json
COPY --chown=appuser:appuser models/experiments_v2/transformer_lr_1e-3_v2.pt models/experiments_v2/transformer_lr_1e-3_v2.pt

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
