"""Analise da avaliacao humana cega (somente apos o CSV ser preenchido).

Este script e independente do restante do projeto (usa apenas a biblioteca
padrao; ``matplotlib`` e opcional e so e usado para os graficos PNG).

Fluxo, em ordem:

1. Le o CSV preenchido pela pessoa avaliadora.
2. Valida o CSV *sem abrir a chave privada*: exatamente 100 IDs unicos, sem
   nomes duplicados, todas as notas obrigatorias preenchidas e inteiras entre
   1 e 5. Se qualquer problema for encontrado, a analise e interrompida, nada
   e gravado e todos os problemas sao listados.
3. Somente depois de o CSV estar integro, le a chave privada e cruza cada ID
   com o modelo responsavel.
4. Calcula medias, desvios-padrao e quantidades por modelo e por condicao, e a
   diferenca entre os modelos.
5. Grava ``blind_evaluation_results.json``, ``blind_evaluation_report.md`` e,
   se possivel, graficos PNG em uma pasta de resultados.

O script nunca altera o CSV nem a chave, nunca descarta avaliacoes, nunca
corrige notas e nao declara um modelo vencedor: apenas descreve os numeros.

Formatos aceitos para a chave privada (JSON). O script identifica o formato
automaticamente e, se nao o reconhecer, informa apenas o *tipo* do problema
(nunca o conteudo da chave):

* ``{"AV001": "A", "AV002": "B", ...}``
* ``{"AV001": {"model": "...", ...}, ...}`` (ou ``modelo``, ``model_name`` ...)
* ``[{"id": "AV001", "model": "..."}, ...]``
* ``{"A": ["AV001", ...], "B": ["AV002", ...]}``
* qualquer um dos anteriores dentro de um objeto envoltorio
  (por exemplo ``{"mapping": {...}}``).

Uso (PowerShell)::

    .\\.venv\\Scripts\\python.exe src\\evaluation\\analyze_blind_evaluation.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import statistics
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

# ============================================================
# 1. CONSTANTES
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

BLIND_DIR = (
    ROOT_DIR / "reports" / "metrics" / "experiments_comparison"
    / "blind_evaluation"
)
DEFAULT_EVALUATION_FILE = BLIND_DIR / "avaliacao_cega_100_nomes_EXCEL.csv"
DEFAULT_KEY_FILE = BLIND_DIR / "CHAVE_PRIVADA_modelos.json"
DEFAULT_OUTPUT_DIR = BLIND_DIR / "results"

EXPECTED_ID_COUNT = 100

CRITERIA: tuple[str, ...] = (
    "naturalidade_1a5",
    "adequacao_categoria_1a5",
    "grafia_1a5",
)
CRITERIA_LABELS: dict[str, str] = {
    "naturalidade_1a5": "Naturalidade",
    "adequacao_categoria_1a5": "Adequação à categoria",
    "grafia_1a5": "Grafia",
}
OVERALL_KEY = "geral"
OVERALL_LABEL = "Média geral (3 critérios)"

REQUIRED_COLUMNS: tuple[str, ...] = (
    "id",
    "condition",
    "generated_name",
    *CRITERIA,
)
MIN_SCORE = 1
MAX_SCORE = 5

RESULTS_JSON = "blind_evaluation_results.json"
RESULTS_REPORT = "blind_evaluation_report.md"
CHART_CRITERIA = "blind_evaluation_by_criterion.png"
CHART_CONDITION = "blind_evaluation_by_condition.png"

MAX_PROBLEMS_PRINTED = 60

_ID_PATTERN = re.compile(r"^[A-Za-z]+\d+$")
_ID_FIELDS = (
    "id", "eval_id", "evaluation_id", "avaliacao_id", "item_id", "anon_id",
)
_MODEL_FIELDS = (
    "modelo", "model", "model_label", "model_name", "modelo_real",
    "model_id", "modelo_id", "source_model", "modelo_origem", "label",
    "modelo_label", "modelo_nome",
)
_CONDITION_FIELDS = ("condition", "condicao", "condição")


# ============================================================
# 2. ERROS E ESTRUTURAS DE DADOS
# ============================================================

class AnalysisError(Exception):
    """A analise nao pode ser considerada concluida.

    Attributes:
        problems: lista completa de problemas encontrados (texto legivel).
    """

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems[:3]) + (" ..." if len(problems) > 3 else ""))
        self.problems = list(problems)


@dataclass(frozen=True)
class RatingRow:
    """Uma linha do CSV preenchido (valores ja convertidos)."""

    row_number: int
    id: str
    condition: str
    generated_name: str
    scores: dict[str, int]
    observations: str


@dataclass
class LoadedEvaluation:
    """Resultado da leitura do CSV (sem validacao semantica)."""

    rows: list[dict[str, str]]
    delimiter: str
    encoding: str
    warnings: list[str] = field(default_factory=list)


@dataclass
class AnalysisResult:
    """Resultado completo de uma analise bem-sucedida."""

    results: dict[str, Any]
    written_files: list[Path]


# ============================================================
# 3. LEITURA DO CSV
# ============================================================

def sha256_of(path: Path) -> str:
    """Retorna o SHA-256 de um arquivo."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _decode(raw: bytes) -> tuple[str, str, list[str]]:
    """Decodifica bytes tentando UTF-8 (com/sem BOM) e depois cp1252."""
    try:
        return raw.decode("utf-8-sig"), "utf-8", []
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
        warning = (
            "O arquivo nao esta em UTF-8; foi lido como Windows-1252. "
            "Prefira salvar como 'CSV UTF-8' no Excel."
        )
        return text, "cp1252", [warning]


def load_evaluation_csv(path: Path) -> LoadedEvaluation:
    """Le o CSV preenchido, detectando delimitador (',' ou ';') e codificacao.

    Linhas totalmente vazias (comuns quando o Excel salva ``;;;;``) sao
    ignoradas. Nenhuma outra linha e descartada.

    Raises:
        AnalysisError: arquivo inexistente, vazio ou sem as colunas esperadas.
    """
    if not path.is_file():
        raise AnalysisError([f"Arquivo de avaliacao nao encontrado: {path}"])

    text, encoding, warnings = _decode(path.read_bytes())
    if not text.strip():
        raise AnalysisError([f"Arquivo de avaliacao vazio: {path}"])

    header_line = text.splitlines()[0]
    delimiter = ";" if header_line.count(";") > header_line.count(",") else ","

    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)
    fieldnames = [(name or "").strip() for name in (reader.fieldnames or [])]
    missing = [col for col in REQUIRED_COLUMNS if col not in fieldnames]
    if missing:
        raise AnalysisError(
            [f"Colunas obrigatorias ausentes no CSV: {', '.join(missing)}"]
        )

    rows: list[dict[str, str]] = []
    for raw_row in reader:
        row = {
            (key or "").strip(): (value or "").strip()
            for key, value in raw_row.items()
            if key is not None
        }
        if not any(row.values()):
            continue
        rows.append(row)

    return LoadedEvaluation(
        rows=rows, delimiter=delimiter, encoding=encoding, warnings=warnings
    )


# ============================================================
# 4. VALIDACAO DO CSV (SEM USAR A CHAVE)
# ============================================================

def parse_score(raw: str) -> int | None:
    """Converte uma nota em inteiro 1-5; devolve ``None`` se invalida.

    Aceita ``"4"``, ``"4.0"`` e ``"4,0"``. Rejeita notas fracionadas
    (``"3,5"``), texto e valores fora de 1-5.
    """
    value = raw.strip().replace(",", ".")
    try:
        number = float(value)
    except ValueError:
        return None
    if not math.isfinite(number) or number != int(number):
        return None
    score = int(number)
    if score < MIN_SCORE or score > MAX_SCORE:
        return None
    return score


def validate_ratings(
    rows: list[dict[str, str]],
    expected_count: int = EXPECTED_ID_COUNT,
) -> tuple[list[RatingRow], list[str], list[str]]:
    """Valida as linhas e devolve ``(avaliacoes, problemas, avisos)``.

    Todas as inconsistencias sao coletadas (nao so a primeira). Se
    ``problemas`` nao estiver vazio, a analise nao deve prosseguir.
    Nenhuma nota e alterada e nenhuma linha e descartada.
    """
    problems: list[str] = []
    warnings: list[str] = []
    ratings: list[RatingRow] = []

    id_rows: dict[str, list[int]] = {}
    name_rows: dict[str, list[str]] = {}

    for index, row in enumerate(rows, start=2):  # linha 1 e o cabecalho
        row_id = row.get("id", "")
        label = row_id or f"linha {index}"

        if not row_id:
            problems.append(f"Linha {index}: ID em branco.")
        else:
            id_rows.setdefault(row_id, []).append(index)

        if not row.get("condition"):
            problems.append(f"{label}: condition em branco.")
        name = row.get("generated_name", "")
        if not name:
            problems.append(f"{label}: generated_name em branco.")
        else:
            name_rows.setdefault(name.casefold(), []).append(label)

        scores: dict[str, int] = {}
        for criterion in CRITERIA:
            raw = row.get(criterion, "")
            if not raw:
                problems.append(f"{label}: nota obrigatoria ausente em {criterion}.")
                continue
            parsed = parse_score(raw)
            if parsed is None:
                problems.append(
                    f"{label}: nota invalida em {criterion} "
                    f"(valor {raw!r}; use inteiros de {MIN_SCORE} a {MAX_SCORE})."
                )
                continue
            scores[criterion] = parsed

        if row_id and name and len(scores) == len(CRITERIA) and row.get("condition"):
            ratings.append(
                RatingRow(
                    row_number=index,
                    id=row_id,
                    condition=row["condition"],
                    generated_name=name,
                    scores=scores,
                    observations=row.get("observacoes", ""),
                )
            )

    for row_id, lines in id_rows.items():
        if len(lines) > 1:
            problems.append(
                f"ID duplicado {row_id} nas linhas {', '.join(map(str, lines))}."
            )
    for name_key, labels in name_rows.items():
        if len(labels) > 1:
            problems.append(
                f"Nome duplicado ({name_key!r}) em {', '.join(labels)}."
            )

    if len(id_rows) != expected_count:
        problems.append(
            f"Esperados exatamente {expected_count} IDs unicos; "
            f"encontrados {len(id_rows)}."
        )

    conditions = {row.get("condition", "") for row in rows if row.get("condition")}
    if len(conditions) != 5:
        warnings.append(
            f"Esperadas 5 condicoes distintas; encontradas {len(conditions)}."
        )

    return ratings, problems, warnings


# ============================================================
# 5. LEITURA DA CHAVE PRIVADA (SOMENTE APOS O CSV ESTAR INTEGRO)
# ============================================================

def _pick_field(record: dict[str, Any], candidates: Iterable[str]) -> str | None:
    """Primeiro campo de ``candidates`` presente em ``record`` (sem caixa)."""
    lowered = {str(key).lower(): key for key in record}
    for name in candidates:
        if name.lower() in lowered:
            return lowered[name.lower()]
    return None


def _extract_mapping(obj: Any) -> dict[str, Any] | None:
    """Localiza, de forma recursiva, o mapeamento ``id -> modelo`` na chave."""
    if isinstance(obj, dict):
        id_keys = [k for k in obj if isinstance(k, str) and _ID_PATTERN.match(k)]
        if len(id_keys) >= 2 and len(id_keys) * 2 >= len(obj):
            return {k: obj[k] for k in id_keys}

        inverted: dict[str, Any] = {}
        for label, value in obj.items():
            if (
                isinstance(value, list)
                and value
                and all(isinstance(v, str) and _ID_PATTERN.match(v) for v in value)
            ):
                for item_id in value:
                    inverted[item_id] = str(label)
        if inverted:
            return inverted

        for value in obj.values():
            found = _extract_mapping(value)
            if found:
                return found

    elif isinstance(obj, list):
        records = [item for item in obj if isinstance(item, dict)]
        if records and len(records) == len(obj):
            mapping: dict[str, Any] = {}
            for record in records:
                id_field = _pick_field(record, _ID_FIELDS)
                if id_field is None:
                    mapping = {}
                    break
                mapping[str(record[id_field])] = record
            if mapping:
                return mapping
        for item in obj:
            found = _extract_mapping(item)
            if found:
                return found
    return None


def _label_of(value: Any) -> str | None:
    """Rotulo do modelo a partir do valor associado ao ID."""
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, dict):
        field_name = _pick_field(value, _MODEL_FIELDS)
        if field_name is not None and isinstance(value[field_name], (str, int)):
            return str(value[field_name]).strip() or None
    return None


def load_key(
    path: Path,
    ids: Iterable[str],
    csv_conditions: dict[str, str] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Le a chave privada e devolve ``(id -> modelo, avisos)``.

    Args:
        path: caminho do JSON da chave.
        ids: IDs que precisam existir na chave.
        csv_conditions: ``id -> condition`` do CSV, usado para conferir a
            condicao quando a chave tambem a registra.

    Raises:
        AnalysisError: chave inexistente, ilegivel, em formato nao
            reconhecido, sem algum dos IDs, com IDs que nao estao no CSV ou
            sem exatamente dois modelos. As mensagens nunca reproduzem
            valores da chave.
    """
    if not path.is_file():
        raise AnalysisError([f"Arquivo da chave privada nao encontrado: {path}"])

    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AnalysisError(
            [f"Chave privada ilegivel ({type(exc).__name__}): {path.name}"]
        ) from exc

    mapping = _extract_mapping(data)
    if not mapping:
        raise AnalysisError(
            ["Formato da chave privada nao reconhecido: nenhum mapeamento "
             "ID -> modelo foi encontrado (veja a docstring do script)."]
        )

    problems: list[str] = []
    warnings: list[str] = []
    id_list = list(ids)

    labels: dict[str, str] = {}
    for item_id, value in mapping.items():
        label = _label_of(value)
        if label is None:
            problems.append(
                f"Chave: nao foi possivel identificar o modelo do ID {item_id}."
            )
        else:
            labels[item_id] = label

    missing = sorted(set(id_list) - set(mapping))
    if missing:
        problems.append(
            f"IDs do CSV ausentes na chave ({len(missing)}): "
            f"{', '.join(missing[:20])}{' ...' if len(missing) > 20 else ''}."
        )
    extra = sorted(set(mapping) - set(id_list))
    if extra:
        problems.append(
            f"IDs da chave que nao existem no CSV ({len(extra)}): "
            f"{', '.join(extra[:20])}{' ...' if len(extra) > 20 else ''}."
        )

    if not problems and len(set(labels.values())) != 2:
        problems.append(
            f"A chave deve identificar exatamente 2 modelos; "
            f"encontrados {len(set(labels.values()))}."
        )

    if csv_conditions and not problems:
        for item_id, value in mapping.items():
            if not isinstance(value, dict):
                continue
            cond_field = _pick_field(value, _CONDITION_FIELDS)
            if cond_field is None:
                continue
            if str(value[cond_field]).strip() != csv_conditions.get(item_id):
                problems.append(
                    f"Condicao do ID {item_id} diverge entre CSV e chave."
                )

    if problems:
        raise AnalysisError(problems)
    return labels, warnings


# ============================================================
# 6. ESTATISTICAS
# ============================================================

def summarize(values: list[float]) -> dict[str, Any]:
    """Resumo descritivo: n, media, desvio-padrao amostral, minimo, maximo."""
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "n": n,
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if n > 1 else None,
        "min": min(values),
        "max": max(values),
    }


def _group_stats(ratings: list[RatingRow]) -> dict[str, Any]:
    """Estatisticas por criterio, geral e distribuicao de notas."""
    block: dict[str, Any] = {"n_names": len(ratings), "criteria": {}}
    for criterion in CRITERIA:
        values = [float(r.scores[criterion]) for r in ratings]
        entry = summarize(values)
        entry["distribution"] = {
            str(score): sum(1 for v in values if int(v) == score)
            for score in range(MIN_SCORE, MAX_SCORE + 1)
        }
        block["criteria"][criterion] = entry
    per_name = [
        statistics.fmean(r.scores[c] for c in CRITERIA) for r in ratings
    ]
    block["overall"] = summarize(per_name)
    return block


def _difference(
    first: dict[str, Any], second: dict[str, Any]
) -> dict[str, Any]:
    """Diferenca ``first - second`` com erro-padrao e IC95% aproximado.

    O IC usa a aproximacao normal (Welch) e serve apenas como indicativo
    descritivo; as notas sao ordinais e provem de uma unica pessoa.
    """
    if not first["n"] or not second["n"]:
        return {"difference": None, "standard_error": None, "approx_95ci": None}
    diff = first["mean"] - second["mean"]
    if first["std"] is None or second["std"] is None:
        return {"difference": diff, "standard_error": None, "approx_95ci": None}
    se = math.sqrt(
        first["std"] ** 2 / first["n"] + second["std"] ** 2 / second["n"]
    )
    return {
        "difference": diff,
        "standard_error": se,
        "approx_95ci": [diff - 1.96 * se, diff + 1.96 * se],
    }


def analyze_ratings(
    ratings: list[RatingRow], model_of: dict[str, str]
) -> dict[str, Any]:
    """Cruza avaliacoes e modelos e calcula todas as estatisticas."""
    labels = sorted(set(model_of.values()))
    if len(labels) != 2:
        raise AnalysisError(
            [f"Sao necessarios exatamente 2 modelos; encontrados {len(labels)}."]
        )
    first_label, second_label = labels
    conditions = sorted({r.condition for r in ratings})

    by_model: dict[str, Any] = {}
    by_model_condition: dict[str, Any] = {}
    for label in labels:
        own = [r for r in ratings if model_of[r.id] == label]
        by_model[label] = _group_stats(own)
        by_model_condition[label] = {
            cond: _group_stats([r for r in own if r.condition == cond])
            for cond in conditions
        }

    def diff_block(stats_a: dict[str, Any], stats_b: dict[str, Any]) -> dict[str, Any]:
        out = {
            criterion: _difference(
                stats_a["criteria"][criterion], stats_b["criteria"][criterion]
            )
            for criterion in CRITERIA
        }
        out[OVERALL_KEY] = _difference(stats_a["overall"], stats_b["overall"])
        return out

    difference = {
        "definition": f"{first_label} - {second_label}",
        "overall_by_criterion": diff_block(by_model[first_label], by_model[second_label]),
        "by_condition": {
            cond: diff_block(
                by_model_condition[first_label][cond],
                by_model_condition[second_label][cond],
            )
            for cond in conditions
        },
    }

    return {
        "models": labels,
        "conditions": conditions,
        "by_model": by_model,
        "by_model_condition": by_model_condition,
        "difference": difference,
    }


# ============================================================
# 7. SAIDAS: JSON, RELATORIO E GRAFICOS
# ============================================================

def _fmt(value: float | None, digits: int = 2) -> str:
    """Formata numero com virgula decimal; ``None`` vira '—'."""
    if value is None:
        return "—"
    return f"{value:.{digits}f}".replace(".", ",")


def _signed(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:+.2f}".replace(".", ",")


def build_report(results: dict[str, Any]) -> str:
    """Monta o relatorio em Markdown (descritivo, sem declarar vencedor)."""
    stats = results["statistics"]
    labels: list[str] = stats["models"]
    first, second = labels
    lines: list[str] = []
    add = lines.append

    add("# Relatório da avaliação humana cega")
    add("")
    add(f"Gerado em {results['generated_at_utc']} (UTC).")
    add("")
    add("## 1. Status e validação")
    add("")
    add(f"- Status: **{results['status']}**")
    add(f"- Avaliações lidas: {results['counts']['ratings']} "
        f"({results['counts']['unique_ids']} IDs únicos)")
    add("- Notas obrigatórias ausentes: 0")
    add("- Notas fora do intervalo 1–5: 0")
    add("- IDs ou nomes duplicados: 0")
    add("- Avaliações descartadas ou notas alteradas: nenhuma")
    for warning in results["validation"]["warnings"]:
        add(f"- Aviso: {warning}")
    add("")
    add("## 2. Resultados por modelo")
    add("")
    add("| Modelo | n | " + " | ".join(CRITERIA_LABELS[c] for c in CRITERIA)
        + f" | {OVERALL_LABEL} |")
    add("|---|---:|" + "---:|" * (len(CRITERIA) + 1))
    for label in labels:
        block = stats["by_model"][label]
        cells = [
            f"{_fmt(block['criteria'][c]['mean'])} (dp {_fmt(block['criteria'][c]['std'])})"
            for c in CRITERIA
        ]
        cells.append(
            f"{_fmt(block['overall']['mean'])} (dp {_fmt(block['overall']['std'])})"
        )
        add(f"| {label} | {block['n_names']} | " + " | ".join(cells) + " |")
    add("")
    add("Valores: média (dp = desvio-padrão amostral). A média geral é a média "
        "das três notas de cada nome, depois a média dos nomes.")
    add("")
    add("## 3. Diferença entre os modelos")
    add("")
    add(f"Diferença = {stats['difference']['definition']} "
        "(positiva: o primeiro modelo recebeu notas médias maiores). "
        "IC95% aproximado pela normal (Welch).")
    add("")
    add("| Critério | Diferença | Erro-padrão | IC95% aproximado |")
    add("|---|---:|---:|---|")
    diffs = stats["difference"]["overall_by_criterion"]
    for key in (*CRITERIA, OVERALL_KEY):
        d = diffs[key]
        ci = d["approx_95ci"]
        ci_text = f"[{_fmt(ci[0])}; {_fmt(ci[1])}]" if ci else "—"
        name = OVERALL_LABEL if key == OVERALL_KEY else CRITERIA_LABELS[key]
        add(f"| {name} | {_signed(d['difference'])} | {_fmt(d['standard_error'])} | {ci_text} |")
    add("")
    add("## 4. Resultados por modelo e condição (média geral)")
    add("")
    add(f"| Condição | n ({first}) | Média ({first}) | dp ({first}) | "
        f"n ({second}) | Média ({second}) | dp ({second}) | Diferença |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for cond in stats["conditions"]:
        a = stats["by_model_condition"][first][cond]["overall"]
        b = stats["by_model_condition"][second][cond]["overall"]
        d = stats["difference"]["by_condition"][cond][OVERALL_KEY]["difference"]
        add(f"| {cond} | {a['n']} | {_fmt(a['mean'])} | {_fmt(a['std'])} | "
            f"{b['n']} | {_fmt(b['mean'])} | {_fmt(b['std'])} | {_signed(d)} |")
    add("")
    add("As médias por critério em cada condição estão em "
        "`blind_evaluation_results.json`.")
    add("")
    add("## 5. Como ler estes números")
    add("")
    add("- **Evidência quantitativa:** as tabelas acima descrevem as notas dadas "
        "por uma pessoa a 50 nomes de cada modelo (10 por condição).")
    add("- **Interpretação subjetiva:** as notas refletem o julgamento de uma "
        "única pessoa; não há medida de concordância entre avaliadores.")
    add("- As notas são ordinais (1–5); médias e desvios são resumos, não "
        "medidas exatas. Com 10 nomes por modelo e condição, as comparações "
        "por condição são exploratórias.")
    add("- Este relatório não declara um modelo vencedor. Semelhança com nomes "
        "do treinamento não deve ser lida como qualidade.")
    add("- Esta avaliação não usa o conjunto de teste e não substitui as "
        "métricas de validação.")
    add("")
    add("## 6. Arquivos de origem")
    add("")
    add(f"- Avaliação: `{results['inputs']['evaluation_file']}` "
        f"(SHA-256 `{results['inputs']['evaluation_sha256']}`)")
    add(f"- Chave: `{results['inputs']['key_file']}` "
        f"(SHA-256 `{results['inputs']['key_sha256']}`)")
    add("")
    return "\n".join(lines)


def write_charts(stats: dict[str, Any], output_dir: Path) -> tuple[list[Path], list[str]]:
    """Gera graficos PNG com matplotlib, se estiver instalado.

    Devolve ``(arquivos, avisos)``. A ausencia do matplotlib nao e um erro.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return [], ["matplotlib nao instalado: graficos PNG nao foram gerados."]

    labels: list[str] = stats["models"]
    colors = ["#0072B2", "#E69F00"]
    markers = ["o", "s"]
    offsets = [-0.12, 0.12]
    written: list[Path] = []

    # Grafico 1: media +- desvio-padrao por criterio.
    keys = [*CRITERIA, OVERALL_KEY]
    names = [CRITERIA_LABELS[c] for c in CRITERIA] + ["Média geral"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, label in enumerate(labels):
        block = stats["by_model"][label]
        means = [block["criteria"][c]["mean"] for c in CRITERIA] + [block["overall"]["mean"]]
        stds = [block["criteria"][c]["std"] or 0.0 for c in CRITERIA] + [block["overall"]["std"] or 0.0]
        xs = [x + offsets[i] for x in range(len(keys))]
        ax.errorbar(xs, means, yerr=stds, fmt=markers[i], color=colors[i],
                    capsize=4, label=label)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(names)
    ax.set_ylim(MIN_SCORE - 0.2, MAX_SCORE + 0.2)
    ax.set_ylabel("Nota (1–5): média ± desvio-padrão")
    ax.set_title("Avaliação cega por critério")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = output_dir / CHART_CRITERIA
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)

    # Grafico 2: media geral por condicao.
    conditions: list[str] = stats["conditions"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, label in enumerate(labels):
        per = stats["by_model_condition"][label]
        means = [per[c]["overall"]["mean"] for c in conditions]
        stds = [per[c]["overall"]["std"] or 0.0 for c in conditions]
        xs = [x + offsets[i] for x in range(len(conditions))]
        ax.errorbar(xs, means, yerr=stds, fmt=markers[i], color=colors[i],
                    capsize=4, label=label)
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels([c.replace("|", "\n") for c in conditions])
    ax.set_ylim(MIN_SCORE - 0.2, MAX_SCORE + 0.2)
    ax.set_ylabel("Média geral (1–5) ± desvio-padrão")
    ax.set_title("Avaliação cega por condição (n = 10 por ponto)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = output_dir / CHART_CONDITION
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)
    return written, []


# ============================================================
# 8. ORQUESTRACAO
# ============================================================

def run_analysis(
    evaluation_file: Path = DEFAULT_EVALUATION_FILE,
    key_file: Path = DEFAULT_KEY_FILE,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    make_charts: bool = True,
    overwrite: bool = False,
    expected_count: int = EXPECTED_ID_COUNT,
) -> AnalysisResult:
    """Executa a analise completa.

    A chave privada so e aberta depois que o CSV passa em toda a validacao.
    Em caso de qualquer problema, levanta ``AnalysisError`` e nao grava nada.

    Raises:
        AnalysisError: dados ausentes ou inconsistentes, ou resultados ja
            existentes (sem ``overwrite``).
    """
    loaded = load_evaluation_csv(evaluation_file)
    ratings, problems, warnings = validate_ratings(loaded.rows, expected_count)
    warnings = [*loaded.warnings, *warnings]
    if problems:
        raise AnalysisError(problems)

    model_of, key_warnings = load_key(
        key_file,
        ids=[r.id for r in ratings],
        csv_conditions={r.id: r.condition for r in ratings},
    )
    warnings.extend(key_warnings)

    statistics_block = analyze_ratings(ratings, model_of)

    for label in statistics_block["models"]:
        count = statistics_block["by_model"][label]["n_names"]
        if count * 2 != len(ratings):
            warnings.append(
                f"Distribuicao desigual entre modelos: {label} tem {count} nomes."
            )
        for cond in statistics_block["conditions"]:
            n = statistics_block["by_model_condition"][label][cond]["n_names"]
            if n != 10:
                warnings.append(
                    f"{label} / {cond}: {n} nomes (esperado 10 por condicao)."
                )

    targets = [output_dir / RESULTS_JSON, output_dir / RESULTS_REPORT]
    if make_charts:
        targets += [output_dir / CHART_CRITERIA, output_dir / CHART_CONDITION]
    existing = [t.name for t in targets if t.exists()]
    if existing and not overwrite:
        raise AnalysisError(
            [f"Resultados ja existem em {output_dir} ({', '.join(existing)}); "
             "use --overwrite para substituir."]
        )

    results: dict[str, Any] = {
        "status": "completed",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "inputs": {
            "evaluation_file": str(evaluation_file),
            "evaluation_sha256": sha256_of(evaluation_file),
            "key_file": str(key_file),
            "key_sha256": sha256_of(key_file),
            "csv_delimiter": loaded.delimiter,
            "csv_encoding": loaded.encoding,
        },
        "counts": {
            "ratings": len(ratings),
            "unique_ids": len({r.id for r in ratings}),
            "rows_with_observations": sum(1 for r in ratings if r.observations),
        },
        "validation": {"errors": [], "warnings": warnings},
        "scale": {"min": MIN_SCORE, "max": MAX_SCORE},
        "statistics": statistics_block,
        "notes": [
            "Notas ordinais de uma unica pessoa avaliadora.",
            "Nenhuma avaliacao foi descartada nem alterada.",
            "Nao ha declaracao de modelo vencedor neste arquivo.",
        ],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    chart_files: list[Path] = []
    if make_charts:
        chart_files, chart_warnings = write_charts(statistics_block, output_dir)
        results["validation"]["warnings"].extend(chart_warnings)
        written.extend(chart_files)

    json_path = output_dir / RESULTS_JSON
    json_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report_path = output_dir / RESULTS_REPORT
    report_path.write_text(build_report(results), encoding="utf-8")
    written = [json_path, report_path, *written]

    return AnalysisResult(results=results, written_files=written)


def _print_problems(problems: list[str]) -> None:
    print("ANALISE NAO CONCLUIDA. Problemas encontrados:", file=sys.stderr)
    for problem in problems[:MAX_PROBLEMS_PRINTED]:
        print(f"  - {problem}", file=sys.stderr)
    if len(problems) > MAX_PROBLEMS_PRINTED:
        print(
            f"  ... e mais {len(problems) - MAX_PROBLEMS_PRINTED} problemas.",
            file=sys.stderr,
        )
    print(f"Total: {len(problems)}. Nenhum resultado foi gravado.", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada. Retorna 0 em sucesso e 1 se a analise nao concluiu."""
    parser = argparse.ArgumentParser(
        description="Analisa a avaliacao humana cega apos o preenchimento do CSV."
    )
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_EVALUATION_FILE,
                        help="CSV preenchido (padrao: copia de trabalho para Excel).")
    parser.add_argument("--key", type=Path, default=DEFAULT_KEY_FILE,
                        help="JSON da chave privada.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Pasta onde gravar os resultados.")
    parser.add_argument("--no-charts", action="store_true",
                        help="Nao gerar graficos PNG.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Permite substituir resultados ja existentes.")
    args = parser.parse_args(argv)

    try:
        outcome = run_analysis(
            evaluation_file=args.evaluation,
            key_file=args.key,
            output_dir=args.output_dir,
            make_charts=not args.no_charts,
            overwrite=args.overwrite,
        )
    except AnalysisError as exc:
        _print_problems(exc.problems)
        return 1

    print("Analise concluida. Arquivos gravados:")
    for path in outcome.written_files:
        print(f"  - {path}")
    for warning in outcome.results["validation"]["warnings"]:
        print(f"Aviso: {warning}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
