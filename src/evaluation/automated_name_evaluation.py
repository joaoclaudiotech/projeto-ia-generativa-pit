"""Avaliacao AUTOMATIZADA (heuristica) dos 100 nomes da avaliacao cega.

ATENCAO: as notas produzidas aqui NAO sao avaliacao humana. Sao calculadas por
regras linguisticas explicitas e deterministicas aplicadas apenas ao *texto do
nome* e a *condicao* indicada. Elas medem aparencia ortografica e fonotatica,
nao existencia, origem, etimologia, referencia biblica nem qualidade real.

Fluxo (a ordem e proposital, para nao enviesar as notas):

1. Le o CSV da avaliacao cega (apenas ``id``, ``condition`` e
   ``generated_name``; as colunas de nota humanas sao ignoradas).
2. Atribui as tres notas (1 a 5) a cada nome. A funcao de pontuacao recebe
   somente ``(nome, condicao)``: ela nao conhece o ID nem o modelo, nao usa
   aleatoriedade, nao consulta os dados de treino/validacao/teste e nao
   consulta nenhuma lista externa de nomes.
3. Grava ``automated_evaluation.csv`` ANTES de abrir a chave privada.
4. So entao le a chave privada e cruza cada ID com o modelo, em memoria.
   A tabela ID -> modelo nunca e gravada em nenhum arquivo de saida.
5. Calcula medias, desvios, distribuicoes e diferencas (por modelo e por
   condicao) e grava JSON, relatorio em Markdown e graficos PNG (se houver
   matplotlib).

As colunas de nota do CSV de saida usam o sufixo ``_auto`` e a coluna
``tipo_avaliacao`` vale ``automatizada``, para que o arquivo nunca seja
confundido com a avaliacao humana nem aceito pelo analisador da avaliacao
humana (``analyze_blind_evaluation.py``).

Uso (PowerShell)::

    .\\.venv\\Scripts\\python.exe src\\evaluation\\automated_name_evaluation.py

Para ver somente as notas, sem abrir a chave::

    .\\.venv\\Scripts\\python.exe src\\evaluation\\automated_name_evaluation.py --scores-only --output-dir <pasta>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:  # execucao via pytest / import como pacote
    from src.evaluation.analyze_blind_evaluation import (
        CRITERIA,
        CRITERIA_LABELS,
        OVERALL_KEY,
        OVERALL_LABEL,
        AnalysisError,
        RatingRow,
        analyze_ratings,
        load_evaluation_csv,
        load_key,
        sha256_of,
    )
except ImportError:  # execucao direta: python src/evaluation/automated_name_evaluation.py
    from analyze_blind_evaluation import (  # type: ignore[no-redef]
        CRITERIA,
        CRITERIA_LABELS,
        OVERALL_KEY,
        OVERALL_LABEL,
        AnalysisError,
        RatingRow,
        analyze_ratings,
        load_evaluation_csv,
        load_key,
        sha256_of,
    )

# ============================================================
# 1. CONSTANTES
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]
BLIND_DIR = (
    ROOT_DIR / "reports" / "metrics" / "experiments_comparison"
    / "blind_evaluation"
)
DEFAULT_INPUT_FILE = BLIND_DIR / "avaliacao_cega_100_nomes_EXCEL.csv"
DEFAULT_KEY_FILE = BLIND_DIR / "CHAVE_PRIVADA_modelos.json"
DEFAULT_OUTPUT_DIR = (
    ROOT_DIR / "reports" / "metrics" / "experiments_comparison"
    / "automated_evaluation"
)

RULES_VERSION = "heuristica-v1"
EVALUATION_TYPE = "automatizada"
EXPECTED_COUNT = 100

OUTPUT_CSV = "automated_evaluation.csv"
OUTPUT_JSON = "automated_evaluation_results.json"
OUTPUT_REPORT = "automated_evaluation_report.md"
CHART_CRITERIA = "automated_evaluation_by_criterion.png"
CHART_CONDITION = "automated_evaluation_by_condition.png"

# Chaves internas das tres notas (iguais as da avaliacao humana, para
# reutilizar as estatisticas); nos arquivos de saida recebem o sufixo _auto.
NATURALIDADE, ADEQUACAO, GRAFIA = CRITERIA
OUTPUT_SCORE_COLUMNS: dict[str, str] = {
    NATURALIDADE: "naturalidade_auto_1a5",
    ADEQUACAO: "adequacao_categoria_auto_1a5",
    GRAFIA: "grafia_auto_1a5",
}

CONDITIONS: tuple[str, ...] = (
    "biblico|masculino",
    "biblico|feminino",
    "brasileiro|popular",
    "brasileiro|intermediario",
    "brasileiro|menos_comum",
)

VOWELS = set("aeiou")
SEMIVOWEL = "y"  # quebra sequencias de consoantes e conta como vogal na regra "sem vogal"
ALPHABET = set("abcdefghijklmnopqrstuvwxyz")

# Duplas de consoantes aceitaveis dentro de um nome (grupos e encontros
# consonantais comuns em portugues e em formas transliteradas). Lista escrita
# a mao a partir de conhecimento fonotatico geral; NAO foi derivada dos dados
# do projeto.
ALLOWED_CONSONANT_PAIRS: frozenset[str] = frozenset(
    "bl br cl cr dr fl fr gl gr pl pr tr sc sl sm sn sp st sw "
    "ch sh th ph rh wh lh nh gn ps kr kl tw ck "
    "lb lc ld lf lg lk lm ln lp ls lt lv lz "
    "mb mp mn nc nd nf ng nj nk ns nt nv nz "
    "rb rc rd rf rg rj rk rl rm rn rp rs rt rv rw rz "
    "sb sd sf sg sj sk sv sz "
    "bd bs bt dm dn dj ds ct pt xc xt xp".split()
)
# Dobros de letras aceitaveis (qualquer outro dobro e penalizado na grafia).
ALLOWED_DOUBLES: frozenset[str] = frozenset(
    "rr ss ll nn mm tt ff cc dd bb pp zz gg".split()
)
# Inicios de nome com 2 ou 3 consoantes aceitaveis.
ALLOWED_ONSETS: frozenset[str] = frozenset(
    "bl br ch cl cr dr fl fr gl gn gr kl kr ph pl pr ps rh sc sh sk sl sm sn "
    "sp st sw th tr tw wh wr str spr spl scr chr thr shr sch".split()
)

# Terminacoes que ajudam a ler a aparencia de nomes de forma "biblica
# transliterada". Servem so para estimar aparencia de forma, nunca para
# afirmar que um nome e (ou nao e) biblico.
MASC_BIBLICAL_ENDINGS = (
    "iah", "ias", "iel", "uel", "ael", "as", "us", "os", "im", "on", "ab",
    "ib", "ob", "ai", "ed", "ad", "am", "an",
)
FEM_BIBLICAL_ENDINGS = (
    "ah", "ia", "ina", "ela", "ith", "eth", "ana", "ara", "ira", "ea", "a",
)
NEUTRAL_BIBLICAL_ENDINGS = ("el",)
# Marcas de estilo tipicamente brasileiro moderno (penalizadas nas condicoes
# biblicas, apenas como aparencia).
BRAZILIAN_STYLE_SUFFIXES = (
    "iane", "ane", "lane", "ilda", "ildo", "eide", "ilde", "ildes", "son",
    "ley", "lyn",
)
BRAZILIAN_STYLE_LETTERS = ("k", "w")

# Perfis de popularidade (apenas proxies estruturais): faixa de comprimento
# em letras e de grupos vocalicos (aproximacao de silabas).
BRAZILIAN_PROFILES: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {
    "brasileiro|popular": ((4, 7), (2, 3)),
    "brasileiro|intermediario": ((5, 9), (2, 4)),
    "brasileiro|menos_comum": ((6, 11), (3, 5)),
}
RARE_LETTERS = set("kwyxz")


# ============================================================
# 2. ESTRUTURAS
# ============================================================

@dataclass(frozen=True)
class NameScore:
    """Notas heuristicas de um nome.

    Attributes:
        scores: notas inteiras de 1 a 5 por criterio (chaves de CRITERIA).
        raw: notas antes do arredondamento (para auditoria).
        flags: regras acionadas, no formato ``criterio:regra(delta)``.
    """

    scores: dict[str, int]
    raw: dict[str, float]
    flags: tuple[str, ...]


@dataclass
class _Accumulator:
    """Acumula pontuacao e registra as regras acionadas."""

    prefix: str
    value: float
    flags: list[str] = field(default_factory=list)

    def add(self, rule: str, delta: float) -> None:
        self.value += delta
        self.flags.append(f"{self.prefix}:{rule}({delta:+.1f})")


# ============================================================
# 3. CARACTERISTICAS DO NOME
# ============================================================

def _round_half_up(value: float) -> int:
    """Arredonda para inteiro 1-5 (metade sempre para cima, deterministico)."""
    clamped = min(5.0, max(1.0, value))
    return int(math.floor(clamped + 0.5))


def _is_consonant(char: str) -> bool:
    return char in ALPHABET and char not in VOWELS and char != SEMIVOWEL


def _runs(parts: list[str], predicate) -> list[str]:
    """Sequencias maximas de letras que satisfazem ``predicate`` (por parte)."""
    runs: list[str] = []
    for part in parts:
        current = ""
        for char in part:
            if predicate(char):
                current += char
            else:
                if current:
                    runs.append(current)
                current = ""
        if current:
            runs.append(current)
    return runs


def _consonant_pairs(parts: list[str]) -> list[str]:
    """Duplas adjacentes de consoantes diferentes (dobros ficam de fora)."""
    pairs: list[str] = []
    for run in _runs(parts, _is_consonant):
        for left, right in zip(run, run[1:]):
            if left != right:
                pairs.append(left + right)
    return pairs


def _vowel_groups(parts: list[str]) -> int:
    return len(_runs(parts, lambda c: c in VOWELS or c == SEMIVOWEL))


def _has_repeated_unit(letters: str) -> bool:
    """True se uma sequencia de 2-3 letras se repete 3+ vezes seguidas."""
    return re.search(r"(.{2,3})\1{2,}", letters) is not None


@dataclass(frozen=True)
class _Features:
    name: str
    parts: list[str]
    letters: str
    length: int
    bad_chars: bool
    hyphen_problem: bool
    short_part: bool
    vowel_ratio: float
    has_vowel: bool
    max_consonant_run: int
    max_vowel_run: int
    bad_pairs: tuple[str, ...]
    bad_doubles: tuple[str, ...]
    triple_letter: bool
    bad_q: bool
    bad_onset: bool
    repeated_unit: bool
    bad_ending: bool
    vowel_groups: int


def _extract_features(name: str) -> _Features:
    """Calcula as caracteristicas estruturais do nome (minusculas)."""
    text = name.strip().lower()
    bad_chars = any(c not in ALPHABET and c != "-" for c in text)
    parts = [p for p in text.split("-")]
    hyphen_problem = "-" in text and any(p == "" for p in parts)
    clean_parts = [
        "".join(c for c in p if c in ALPHABET) for p in parts if p != ""
    ]
    letters = "".join(clean_parts)
    length = len(letters)
    short_part = "-" in text and any(len(p) < 2 for p in clean_parts)

    vowels = sum(1 for c in letters if c in VOWELS or c == SEMIVOWEL)
    consonant_runs = _runs(clean_parts, _is_consonant)
    vowel_runs = _runs(clean_parts, lambda c: c in VOWELS)

    doubles = sorted({
        a + b for part in clean_parts for a, b in zip(part, part[1:])
        if a == b and a + b not in ALLOWED_DOUBLES
    })
    bad_pairs = tuple(sorted({
        pair for pair in _consonant_pairs(clean_parts)
        if pair not in ALLOWED_CONSONANT_PAIRS
    }))
    triple = any(
        re.search(r"(.)\1\1", part) is not None for part in clean_parts
    )
    bad_q = any(
        re.search(r"q(?!u)", part) is not None for part in clean_parts
    )

    onset = ""
    for char in clean_parts[0] if clean_parts else "":
        if _is_consonant(char):
            onset += char
        else:
            break
    bad_onset = len(onset) >= 2 and onset not in ALLOWED_ONSETS and len(set(onset)) > 1

    return _Features(
        name=text,
        parts=clean_parts,
        letters=letters,
        length=length,
        bad_chars=bad_chars,
        hyphen_problem=hyphen_problem,
        short_part=short_part,
        vowel_ratio=(vowels / length) if length else 0.0,
        has_vowel=vowels > 0,
        max_consonant_run=max((len(r) for r in consonant_runs), default=0),
        max_vowel_run=max((len(r) for r in vowel_runs), default=0),
        bad_pairs=bad_pairs,
        bad_doubles=tuple(doubles),
        triple_letter=triple,
        bad_q=bad_q,
        bad_onset=bad_onset,
        repeated_unit=_has_repeated_unit(letters),
        bad_ending=bool(letters) and letters[-1] in "qjvw",
        vowel_groups=_vowel_groups(clean_parts),
    )


# ============================================================
# 4. CRITERIOS
# ============================================================

def _score_naturalidade(f: _Features) -> _Accumulator:
    """Naturalidade: parece um nome proprio pronunciavel e plausivel?"""
    acc = _Accumulator("naturalidade", 5.0)
    if f.length == 0:
        acc.add("sem_letras", -4.0)
        return acc
    if f.length == 1:
        acc.add("comprimento_1", -4.0)
    elif f.length == 2:
        acc.add("comprimento_2", -2.5)
    elif f.length > 13:
        acc.add("comprimento>13", -2.5)
    elif f.length > 10:
        acc.add("comprimento>10", -1.0)

    if not f.has_vowel:
        acc.add("sem_vogal", -3.0)
    elif f.length >= 3:
        if f.vowel_ratio < 0.15 or f.vowel_ratio > 0.85:
            acc.add("proporcao_vogais_extrema", -2.0)
        elif f.vowel_ratio < 0.25 or f.vowel_ratio > 0.75:
            acc.add("proporcao_vogais_desequilibrada", -1.0)

    if f.max_consonant_run >= 4:
        acc.add("consoantes_seguidas>=4", -2.5)
    if f.max_vowel_run >= 4:
        acc.add("vogais_seguidas>=4", -2.5)
    elif f.max_vowel_run == 3:
        acc.add("vogais_seguidas=3", -0.5)

    if len(f.bad_pairs) >= 2:
        acc.add("encontros_consonantais_improvaveis>=2", -1.5)
    elif len(f.bad_pairs) == 1:
        acc.add("encontro_consonantal_improvavel", -0.5)

    if f.bad_onset:
        acc.add("inicio_improvavel", -1.0)
    if f.bad_ending:
        acc.add("terminacao_improvavel", -1.0)
    if f.repeated_unit:
        acc.add("unidade_repetida", -1.5)
    if "-" in f.name:
        acc.add("hifen", -0.5)
    if f.short_part:
        acc.add("parte_curta_apos_hifen", -1.5)
    return acc


def _score_grafia(f: _Features) -> _Accumulator:
    """Grafia: a escrita e legivel e ortograficamente coerente?"""
    acc = _Accumulator("grafia", 5.0)
    if f.length == 0:
        acc.add("sem_letras", -4.0)
        return acc
    if f.bad_chars:
        acc.add("caractere_fora_do_alfabeto", -2.5)
    if f.hyphen_problem:
        acc.add("hifen_mal_posicionado", -2.0)
    if f.short_part:
        acc.add("parte_curta_apos_hifen", -1.0)
    if f.length == 1:
        acc.add("comprimento_1", -2.5)
    elif f.length == 2:
        acc.add("comprimento_2", -1.0)
    if f.triple_letter:
        acc.add("letra_repetida_3x", -2.0)
    if f.bad_doubles:
        acc.add("dobro_incomum", -min(2.0, 1.0 * len(f.bad_doubles)))
    if f.bad_q:
        acc.add("q_sem_u", -1.5)
    if f.bad_pairs:
        acc.add("encontro_consonantal_improvavel", -min(3.0, 1.0 * len(f.bad_pairs)))
    if f.max_consonant_run >= 4:
        acc.add("consoantes_seguidas>=4", -1.5)
    if f.max_vowel_run >= 4:
        acc.add("vogais_seguidas>=4", -1.5)
    return acc


def _distance_to_range(value: int, bounds: tuple[int, int]) -> int:
    low, high = bounds
    if value < low:
        return low - value
    if value > high:
        return value - high
    return 0


def _ends_with_any(text: str, endings: tuple[str, ...]) -> bool:
    return any(text.endswith(e) for e in endings)


def _score_adequacao(f: _Features, condition: str) -> _Accumulator:
    """Adequacao: a aparencia do nome combina com a condicao indicada?

    Para condicoes biblicas avalia somente a aparencia de forma; nao afirma
    que um nome e biblico. Para condicoes brasileiras usa proxies estruturais
    de popularidade (comprimento e numero de silabas aproximado).
    """
    letters = f.letters
    if condition.startswith("biblico|"):
        gender = condition.split("|", 1)[1]
        acc = _Accumulator("adequacao", 3.0)
        is_masc = _ends_with_any(letters, MASC_BIBLICAL_ENDINGS)
        is_fem = _ends_with_any(letters, FEM_BIBLICAL_ENDINGS)
        if is_masc and is_fem:
            acc.add("terminacao_ambigua_estilo_biblico", 0.5)
        elif (gender == "masculino" and is_masc) or (gender == "feminino" and is_fem):
            acc.add("terminacao_compativel_com_genero_e_estilo", 1.0)
        elif is_masc or is_fem:
            acc.add("terminacao_tipica_do_outro_genero", -0.5)
        elif _ends_with_any(letters, NEUTRAL_BIBLICAL_ENDINGS):
            acc.add("terminacao_neutra_estilo_biblico", 0.5)
        if re.search(r"[aeiou]h|sh|th|ch|ph", letters) or any(c in letters for c in "jz"):
            acc.add("grafia_de_estilo_transliterado", 0.5)
        if (
            any(c in letters for c in BRAZILIAN_STYLE_LETTERS)
            or _ends_with_any(letters, BRAZILIAN_STYLE_SUFFIXES)
        ):
            acc.add("marca_de_estilo_brasileiro_moderno", -1.0)
        return acc

    length_range, groups_range = BRAZILIAN_PROFILES[condition]
    acc = _Accumulator("adequacao", 3.5)
    if letters and (letters[-1] in VOWELS or letters[-1] in "lrsmnz"):
        acc.add("terminacao_comum_em_portugues", 0.5)
    elif letters:
        acc.add("terminacao_pouco_comum_em_portugues", -0.5)

    distance = (
        _distance_to_range(f.length, length_range)
        + _distance_to_range(f.vowel_groups, groups_range)
    )
    if distance == 0:
        acc.add("perfil_estrutural_dentro_da_faixa", 1.0)
    elif distance <= 1:
        acc.add("perfil_estrutural_quase_na_faixa", 0.5)
    elif distance <= 2:
        pass
    elif distance <= 4:
        acc.add("perfil_estrutural_fora_da_faixa", -1.0)
    else:
        acc.add("perfil_estrutural_muito_fora_da_faixa", -1.5)

    rare = sum(1 for c in letters if c in RARE_LETTERS)
    if condition == "brasileiro|popular":
        if rare >= 2:
            acc.add("letras_raras>=2", -1.0)
        elif rare == 1:
            acc.add("letra_rara", -0.5)
    elif condition == "brasileiro|intermediario" and rare >= 2:
        acc.add("letras_raras>=2", -0.5)
    return acc


def evaluate_name(name: str, condition: str) -> NameScore:
    """Avalia um nome. Funcao pura: depende apenas de ``name`` e ``condition``.

    Args:
        name: nome gerado.
        condition: uma das cinco condicoes do projeto.

    Returns:
        ``NameScore`` com notas inteiras 1-5, notas brutas e regras acionadas.

    Raises:
        ValueError: condicao desconhecida.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"Condicao desconhecida: {condition!r}")
    features = _extract_features(name)
    natural = _score_naturalidade(features)
    spelling = _score_grafia(features)
    adequacy = _score_adequacao(features, condition)

    scores = {
        NATURALIDADE: _round_half_up(natural.value),
        GRAFIA: _round_half_up(spelling.value),
    }
    cap = min(scores[NATURALIDADE], scores[GRAFIA]) + 1
    raw_adequacy = adequacy.value
    adequacy_score = _round_half_up(raw_adequacy)
    if adequacy_score > cap:
        adequacy.flags.append(
            f"adequacao:limitada_pela_plausibilidade(teto {cap})"
        )
        adequacy_score = cap
    scores[ADEQUACAO] = adequacy_score

    return NameScore(
        scores={c: scores[c] for c in CRITERIA},
        raw={
            NATURALIDADE: natural.value,
            ADEQUACAO: raw_adequacy,
            GRAFIA: spelling.value,
        },
        flags=tuple(natural.flags + adequacy.flags + spelling.flags),
    )


# ============================================================
# 5. LEITURA, VALIDACAO E CSV DE SAIDA
# ============================================================

@dataclass(frozen=True)
class ScoredName:
    """Linha do CSV de saida."""

    id: str
    condition: str
    generated_name: str
    score: NameScore


def read_names(input_file: Path, expected_count: int = EXPECTED_COUNT) -> list[dict[str, str]]:
    """Le id/condition/generated_name do CSV da avaliacao cega.

    As colunas de nota humanas (vazias ou nao) sao ignoradas.

    Raises:
        AnalysisError: arquivo invalido, IDs duplicados, contagem diferente
            da esperada, nomes vazios ou condicao desconhecida.
    """
    loaded = load_evaluation_csv(input_file)
    problems: list[str] = []
    seen: set[str] = set()
    names: list[dict[str, str]] = []
    for index, row in enumerate(loaded.rows, start=2):
        row_id = row.get("id", "")
        name = row.get("generated_name", "")
        condition = row.get("condition", "")
        if not row_id:
            problems.append(f"Linha {index}: ID em branco.")
        elif row_id in seen:
            problems.append(f"ID duplicado {row_id}.")
        seen.add(row_id)
        if not name:
            problems.append(f"{row_id or index}: generated_name em branco.")
        if condition not in CONDITIONS:
            problems.append(f"{row_id or index}: condicao desconhecida {condition!r}.")
        names.append({"id": row_id, "condition": condition, "generated_name": name})
    if len(seen) != expected_count or len(names) != expected_count:
        problems.append(
            f"Esperados exatamente {expected_count} nomes com IDs unicos; "
            f"encontrados {len(names)} linhas e {len(seen)} IDs."
        )
    if problems:
        raise AnalysisError(problems)
    return names


def score_all(names: list[dict[str, str]]) -> list[ScoredName]:
    """Aplica ``evaluate_name`` a todos os nomes, preservando a ordem."""
    return [
        ScoredName(
            id=item["id"],
            condition=item["condition"],
            generated_name=item["generated_name"],
            score=evaluate_name(item["generated_name"], item["condition"]),
        )
        for item in names
    ]


def write_scores_csv(scored: list[ScoredName], path: Path) -> None:
    """Grava o CSV de notas automatizadas (UTF-8 com BOM, separador ';')."""
    header = [
        "id", "condition", "generated_name",
        *OUTPUT_SCORE_COLUMNS.values(),
        "tipo_avaliacao", "regras_acionadas",
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, delimiter=";", lineterminator="\r\n")
        writer.writerow(header)
        for item in scored:
            writer.writerow([
                item.id, item.condition, item.generated_name,
                *(item.score.scores[c] for c in CRITERIA),
                EVALUATION_TYPE, " | ".join(item.score.flags),
            ])


# ============================================================
# 6. RELATORIO E GRAFICOS
# ============================================================

def _display_path(path: Path) -> str:
    """Caminho relativo a raiz do projeto (portavel entre Windows e Linux)."""
    try:
        return path.resolve().relative_to(ROOT_DIR).as_posix()
    except ValueError:
        return path.name


def _fmt(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}".replace(".", ",")


def _signed(value: float | None) -> str:
    return "—" if value is None else f"{value:+.2f}".replace(".", ",")


def discrimination(scored: list["ScoredName"]) -> dict[str, dict[str, Any]]:
    """Poder de discriminacao de cada criterio: nota mais frequente e sua fatia.

    Uma fatia alta (>= 80%) indica efeito de teto/piso: o criterio quase nao
    distingue os nomes e as diferencas entre modelos nele tem pouco peso.
    """
    out: dict[str, dict[str, Any]] = {}
    total = len(scored)
    for criterion in CRITERIA:
        counts = {s: 0 for s in range(1, 6)}
        for item in scored:
            counts[item.score.scores[criterion]] += 1
        modal = max(counts, key=lambda k: (counts[k], k))
        share = counts[modal] / total if total else 0.0
        out[criterion] = {
            "modal_score": modal,
            "modal_share": share,
            "distinct_scores_used": sum(1 for v in counts.values() if v),
            "limited_discrimination": share >= 0.8,
        }
    return out


def build_report(results: dict[str, Any]) -> str:
    """Relatorio em Markdown, descritivo e sem declarar vencedor."""
    stats = results["statistics"]
    first, second = stats["models"]
    lines: list[str] = []
    add = lines.append

    add("# Relatório da avaliação AUTOMATIZADA dos 100 nomes")
    add("")
    add("> **Atenção: estas notas são heurísticas e automatizadas. NÃO são "
        "avaliação humana e não a substituem.** Elas medem a aparência "
        "ortográfica e fonotática dos nomes por regras explícitas, não a "
        "qualidade real, a existência, a origem ou o significado dos nomes.")
    add("")
    add(f"Gerado em {results['generated_at_utc']} (UTC). Regras: "
        f"`{results['rules_version']}`.")
    add("")
    add("## 1. Como as notas foram atribuídas")
    add("")
    add("- Cada nome recebe três notas inteiras de 1 a 5 por regras "
        "determinísticas: sem aleatoriedade, sem modelo de linguagem, sem "
        "consulta aos dados de treino, validação ou teste, e sem lista "
        "externa de nomes.")
    add("- A função de nota recebe só o **texto do nome** e a **condição**. "
        "Ela não conhece o ID nem o modelo que gerou o nome.")
    add("- As notas foram gravadas em `automated_evaluation.csv` **antes** de "
        "a chave privada ser aberta. O cruzamento ID → modelo foi feito só "
        "em memória e não é gravado em nenhum arquivo.")
    add(f"- SHA-256 do CSV de notas (gravado antes da chave): "
        f"`{results['inputs']['scores_csv_sha256']}`.")
    add("- Cada nota parte de 5 (ou de uma base, na adequação) e perde pontos "
        "quando uma regra é acionada; o CSV lista as regras de cada nome "
        "(`regras_acionadas`).")
    add("")
    add("### Critérios")
    add("")
    add("**Naturalidade** (começa em 5): penaliza comprimento muito curto "
        "(1–2 letras) ou muito longo (>10, >13), ausência de vogais, "
        "proporção de vogais desequilibrada, 4+ consoantes ou 4+ vogais "
        "seguidas, encontros de consoantes improváveis, início ou "
        "terminação improváveis (q, j, v, w), repetição de unidade "
        "(\"lalala\") e hífens.")
    add("")
    add("**Grafia** (começa em 5): penaliza caracteres fora de a–z e hífen, "
        "hífen mal posicionado, letra repetida 3 vezes, dobros incomuns "
        "(ex.: ii, hh), `q` sem `u`, encontros de consoantes fora de uma "
        "lista de encontros aceitáveis, 4+ consoantes ou vogais seguidas e "
        "nomes de 1–2 letras.")
    add("")
    add("**Adequação à categoria**:")
    add("")
    add("- *Bíblico masculino/feminino* (base 3, neutra: sem fonte confiável "
        "não se afirma que um nome é bíblico): soma pontos se a terminação "
        "tem aparência de forma transliterada compatível com o gênero "
        "indicado, e perde se a terminação é típica do outro gênero ou se "
        "o nome tem marcas de estilo brasileiro moderno (k, w, sufixos como "
        "-iane, -son). Isto mede **aparência de forma**, não origem bíblica.")
    add("- *Brasileiro popular/intermediário/menos comum* (base 3,5): soma "
        "pontos se a terminação é comum em português e se o comprimento e "
        "o número de grupos de vogais (aproximação de sílabas) ficam dentro "
        "de uma faixa esperada para a categoria (popular: 4–7 letras e 2–3 "
        "grupos; intermediário: 5–9 e 2–4; menos comum: 6–11 e 3–5); em "
        "\"popular\" penaliza letras raras (k, w, y, x, z). Isto é uma "
        "**aproximação estrutural**; a frequência real dos nomes não foi "
        "consultada.")
    add("- Em todas as condições, a adequação não passa de 1 ponto acima da "
        "menor nota entre naturalidade e grafia (um nome que não parece nome "
        "não pode ser muito adequado).")
    add("")
    add("## 2. Resultados por modelo")
    add("")
    add("| Modelo | n | " + " | ".join(CRITERIA_LABELS[c] for c in CRITERIA)
        + f" | {OVERALL_LABEL} |")
    add("|---|---:|" + "---:|" * (len(CRITERIA) + 1))
    for label in stats["models"]:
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
    add("Valores: média (dp = desvio-padrão amostral). A média geral é a "
        "média das três notas de cada nome, depois a média dos nomes.")
    add("")
    add("### Distribuição das notas (contagem de nomes por nota)")
    add("")
    add("| Modelo | Critério | 1 | 2 | 3 | 4 | 5 |")
    add("|---|---|---:|---:|---:|---:|---:|")
    for label in stats["models"]:
        for c in CRITERIA:
            dist = stats["by_model"][label]["criteria"][c]["distribution"]
            add(f"| {label} | {CRITERIA_LABELS[c]} | "
                + " | ".join(str(dist[str(s)]) for s in range(1, 6)) + " |")
    add("")
    add("### Poder de discriminação das regras")
    add("")
    add("| Critério | Nota mais frequente | % dos 100 nomes | Notas distintas usadas |")
    add("|---|---:|---:|---:|")
    for c in CRITERIA:
        d = results["discrimination"][c]
        add(f"| {CRITERIA_LABELS[c]} | {d['modal_score']} | "
            f"{_fmt(d['modal_share'] * 100, 0)}% | {d['distinct_scores_used']} |")
    limited = [CRITERIA_LABELS[c] for c in CRITERIA
               if results["discrimination"][c]["limited_discrimination"]]
    if limited:
        add("")
        add("**Efeito de teto/piso:** em " + " e ".join(limited) + ", mais de 80% "
            "dos nomes recebeu a mesma nota. Nesses critérios as regras quase "
            "não distinguem os nomes; as médias e diferenças acima têm pouco "
            "poder informativo e não devem ser usadas para comparar os modelos "
            "nesses critérios.")
    add("")
    add("## 3. Diferença entre os modelos")
    add("")
    add(f"Diferença = {stats['difference']['definition']} (positiva: o "
        "primeiro modelo recebeu notas heurísticas médias maiores). O IC95% "
        "é uma aproximação normal (Welch) e reflete apenas a variação entre "
        "os 50 nomes de cada modelo; **não** mede a validade das regras.")
    add("")
    add("| Critério | Diferença | Erro-padrão | IC95% aproximado |")
    add("|---|---:|---:|---|")
    for key in (*CRITERIA, OVERALL_KEY):
        d = stats["difference"]["overall_by_criterion"][key]
        ci = d["approx_95ci"]
        ci_text = f"[{_fmt(ci[0])}; {_fmt(ci[1])}]" if ci else "—"
        name = OVERALL_LABEL if key == OVERALL_KEY else CRITERIA_LABELS[key]
        add(f"| {name} | {_signed(d['difference'])} | {_fmt(d['standard_error'])} | {ci_text} |")
    add("")
    add("## 4. Resultados por condição (média geral das três notas)")
    add("")
    add(f"| Condição | n ({first}) | Média ({first}) | dp ({first}) | "
        f"n ({second}) | Média ({second}) | dp ({second}) | Diferença |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for cond in stats["conditions"]:
        a = stats["by_model_condition"][first][cond]["overall"]
        b = stats["by_model_condition"][second][cond]["overall"]
        d = stats["difference"]["by_condition"][cond][OVERALL_KEY]["difference"]
        add(f"| {cond.replace('|', chr(92) + '|')} | {a['n']} | {_fmt(a['mean'])} | {_fmt(a['std'])} | "
            f"{b['n']} | {_fmt(b['mean'])} | {_fmt(b['std'])} | {_signed(d)} |")
    add("")
    add("As médias por critério e por condição estão em "
        "`automated_evaluation_results.json`. Com 10 nomes por modelo e "
        "condição, as comparações por condição são exploratórias.")
    add("")
    add("## 5. Leitura dos números (sem declarar vencedor)")
    add("")
    overall = stats["difference"]["overall_by_criterion"][OVERALL_KEY]
    ci = overall["approx_95ci"]
    add(f"- Na média geral das notas heurísticas, a diferença "
        f"({stats['difference']['definition']}) foi {_signed(overall['difference'])}"
        + (f", com IC95% aproximado [{_fmt(ci[0])}; {_fmt(ci[1])}]." if ci else "."))
    add("- Isto descreve **como as regras pontuaram as aparências dos nomes**. "
        "Não permite concluir que um modelo é melhor: as regras são "
        "heurísticas, não foram validadas contra julgamento humano e podem "
        "favorecer padrões que não correspondem à qualidade real.")
    add("")
    add("## 6. Limitações da avaliação automatizada")
    add("")
    add("- **Regras escritas a mão**: as listas de encontros de consoantes, "
        "terminações e faixas por categoria foram definidas por conhecimento "
        "geral, não validadas empiricamente; outras escolhas razoáveis dariam "
        "notas diferentes.")
    add("- **Só aparência de forma**: não se verifica se o nome existe, é "
        "bíblico, é raro ou frequente, nem seu significado ou origem. Nenhuma "
        "referência bíblica ou etimológica foi usada.")
    add("- **Adequação bíblica** é a nota mais frágil: terminações e gênero "
        "têm muitas exceções; ela mede só semelhança de forma.")
    add("- **Adequação brasileira** usa comprimento e número de sílabas como "
        "substitutos de popularidade; a frequência real (IBGE) não foi "
        "consultada de propósito, para não premiar a memorização de nomes "
        "do treinamento.")
    add("- **Correlação entre critérios**: algumas regras (por exemplo, "
        "encontros de consoantes) afetam mais de uma nota.")
    add("- **Efeito de teto/piso**: a escala foi calculada em passos "
        "discretos; muitas notas podem se concentrar em poucos valores.")
    add("- **Amostra pequena**: 50 nomes por modelo e 10 por condição e "
        "modelo.")
    add("- **Possíveis vieses**: uma regra pode favorecer sem querer o estilo "
        "de um dos modelos (por exemplo, nomes mais curtos). Nenhuma regra "
        "usa o modelo, mas isso não elimina o viés.")
    add("")
    add("## 7. Por que isto não substitui a avaliação humana")
    add("")
    add("- Julgar se um nome \"parece natural\" ou \"combina com a categoria\" "
        "depende de conhecimento cultural e linguístico que regras simples "
        "não capturam.")
    add("- As regras não foram calibradas com avaliadores humanos, então "
        "não se sabe quanto concordam com eles.")
    add("- A avaliação humana cega continua necessária para a conclusão "
        "acadêmica; estas notas servem como triagem e como segundo olhar "
        "descritivo.")
    add("")
    add("## 8. Arquivos")
    add("")
    add(f"- Notas: `{OUTPUT_CSV}` (coluna `tipo_avaliacao` = `{EVALUATION_TYPE}`)")
    add(f"- Entrada: `{results['inputs']['names_file']}` "
        f"(SHA-256 `{results['inputs']['names_sha256']}`)")
    add(f"- Chave: `{results['inputs']['key_file']}` "
        f"(SHA-256 `{results['inputs']['key_sha256']}`); conteúdo não reproduzido")
    add("")
    return "\n".join(lines)


def write_charts(stats: dict[str, Any], output_dir: Path) -> tuple[list[Path], list[str]]:
    """Graficos PNG (media +- dp) se matplotlib estiver instalado."""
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

    keys = [*CRITERIA, OVERALL_KEY]
    names = [CRITERIA_LABELS[c] for c in CRITERIA] + ["Média geral"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, label in enumerate(labels):
        block = stats["by_model"][label]
        means = [block["criteria"][c]["mean"] for c in CRITERIA] + [block["overall"]["mean"]]
        stds = [block["criteria"][c]["std"] or 0.0 for c in CRITERIA] + [block["overall"]["std"] or 0.0]
        ax.errorbar([x + offsets[i] for x in range(len(keys))], means, yerr=stds,
                    fmt=markers[i], color=colors[i], capsize=4, label=label)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(names)
    ax.set_ylim(0.8, 5.2)
    ax.set_ylabel("Nota heurística (1–5): média ± dp")
    ax.set_title("Avaliação AUTOMATIZADA (heurística), não humana")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = output_dir / CHART_CRITERIA
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)

    conditions: list[str] = stats["conditions"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, label in enumerate(labels):
        per = stats["by_model_condition"][label]
        means = [per[c]["overall"]["mean"] for c in conditions]
        stds = [per[c]["overall"]["std"] or 0.0 for c in conditions]
        ax.errorbar([x + offsets[i] for x in range(len(conditions))], means, yerr=stds,
                    fmt=markers[i], color=colors[i], capsize=4, label=label)
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels([c.replace("|", "\n") for c in conditions])
    ax.set_ylim(0.8, 5.2)
    ax.set_ylabel("Média geral heurística (1–5) ± dp")
    ax.set_title("Avaliação AUTOMATIZADA por condição (n = 10 por ponto)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = output_dir / CHART_CONDITION
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)
    return written, []


# ============================================================
# 7. ORQUESTRACAO
# ============================================================

@dataclass
class RunResult:
    """Resultado de ``run_evaluation``."""

    scored: list[ScoredName]
    results: dict[str, Any] | None
    written_files: list[Path]


def run_evaluation(
    input_file: Path = DEFAULT_INPUT_FILE,
    key_file: Path = DEFAULT_KEY_FILE,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    make_charts: bool = True,
    overwrite: bool = False,
    scores_only: bool = False,
    expected_count: int = EXPECTED_COUNT,
) -> RunResult:
    """Executa a avaliacao automatizada.

    A ordem e fixa: notas -> CSV gravado -> chave lida -> estatisticas.

    Raises:
        AnalysisError: entrada invalida, resultados ja existentes (sem
            ``overwrite``) ou chave inconsistente. Se a chave falhar, o CSV de
            notas ja foi gravado (as notas nao dependem da chave).
    """
    names = read_names(input_file, expected_count)

    targets = [output_dir / OUTPUT_CSV]
    if not scores_only:
        targets += [output_dir / OUTPUT_JSON, output_dir / OUTPUT_REPORT]
        if make_charts:
            targets += [output_dir / CHART_CRITERIA, output_dir / CHART_CONDITION]
    existing = [t.name for t in targets if t.exists()]
    if existing and not overwrite:
        raise AnalysisError(
            [f"Resultados ja existem em {output_dir} ({', '.join(existing)}); "
             "use --overwrite para substituir."]
        )

    scored = score_all(names)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / OUTPUT_CSV
    write_scores_csv(scored, csv_path)
    written = [csv_path]
    if scores_only:
        return RunResult(scored=scored, results=None, written_files=written)

    # --- A partir daqui a chave privada pode ser aberta. ---
    model_of, key_warnings = load_key(
        key_file,
        ids=[s.id for s in scored],
        csv_conditions={s.id: s.condition for s in scored},
    )
    ratings = [
        RatingRow(
            row_number=index,
            id=s.id,
            condition=s.condition,
            generated_name=s.generated_name,
            scores=dict(s.score.scores),
            observations="",
        )
        for index, s in enumerate(scored, start=2)
    ]
    stats = analyze_ratings(ratings, model_of)

    warnings = list(key_warnings)
    for label in stats["models"]:
        total = stats["by_model"][label]["n_names"]
        if total * 2 != len(scored):
            warnings.append(f"Distribuicao desigual: {label} tem {total} nomes.")
        for cond in stats["conditions"]:
            n = stats["by_model_condition"][label][cond]["n_names"]
            if n != 10:
                warnings.append(f"{label} / {cond}: {n} nomes (esperado 10).")

    results: dict[str, Any] = {
        "evaluation_type": EVALUATION_TYPE,
        "disclaimer": (
            "Avaliacao heuristica automatizada; NAO e avaliacao humana e nao a "
            "substitui."
        ),
        "rules_version": RULES_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "inputs": {
            "names_file": _display_path(input_file),
            "names_sha256": sha256_of(input_file),
            "key_file": _display_path(key_file),
            "key_sha256": sha256_of(key_file),
            "scores_csv_sha256": sha256_of(csv_path),
        },
        "counts": {
            "names_evaluated": len(scored),
            "unique_ids": len({s.id for s in scored}),
        },
        "validation": {"errors": [], "warnings": warnings},
        "scale": {"min": 1, "max": 5},
        "discrimination": discrimination(scored),
        "statistics": stats,
        "limitations": [
            "Regras escritas a mao e nao validadas contra julgamento humano.",
            "Mede aparencia ortografica/fonotatica; nao verifica existencia, "
            "origem biblica, etimologia nem frequencia real.",
            "Nao declara vencedor; nao substitui a avaliacao humana cega.",
        ],
    }

    if make_charts:
        chart_files, chart_warnings = write_charts(stats, output_dir)
        results["validation"]["warnings"].extend(chart_warnings)
        written.extend(chart_files)

    json_path = output_dir / OUTPUT_JSON
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = output_dir / OUTPUT_REPORT
    report_path.write_text(build_report(results), encoding="utf-8")
    written = [csv_path, json_path, report_path, *written[1:]]
    return RunResult(scored=scored, results=results, written_files=written)


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada: retorna 0 em sucesso e 1 se nao foi possivel concluir."""
    parser = argparse.ArgumentParser(
        description="Avaliacao automatizada (heuristica) dos 100 nomes."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_FILE)
    parser.add_argument("--key", type=Path, default=DEFAULT_KEY_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--no-charts", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--scores-only", action="store_true",
                        help="So calcula e grava as notas; NAO abre a chave.")
    args = parser.parse_args(argv)

    try:
        outcome = run_evaluation(
            input_file=args.input,
            key_file=args.key,
            output_dir=args.output_dir,
            make_charts=not args.no_charts,
            overwrite=args.overwrite,
            scores_only=args.scores_only,
        )
    except AnalysisError as exc:
        print("AVALIACAO NAO CONCLUIDA. Problemas:", file=sys.stderr)
        for problem in exc.problems[:60]:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    print("Avaliacao automatizada (heuristica, NAO humana) concluida. Arquivos:")
    for path in outcome.written_files:
        print(f"  - {path}")
    if outcome.results:
        for warning in outcome.results["validation"]["warnings"]:
            print(f"Aviso: {warning}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
