"""Testes da avaliacao automatizada (heuristica) dos 100 nomes.

Os testes de pipeline usam dados sinteticos em ``tmp_path`` (nunca a chave
real). Os testes marcados como "saidas reais" so rodam se a avaliacao
automatizada ja tiver sido executada no projeto e verificam apenas os
arquivos de saida (que nao contem o mapeamento ID -> modelo).
"""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluation import automated_name_evaluation as ane
from src.evaluation.analyze_blind_evaluation import AnalysisError, CRITERIA

CONDITIONS = list(ane.CONDITIONS)
SYLLABLES = ["ma", "ri", "jo", "an", "el", "da", "ni", "lu", "ca", "be"]
INPUT_HEADER = [
    "id", "condition", "generated_name",
    "naturalidade_1a5", "adequacao_categoria_1a5", "grafia_1a5", "observacoes",
]
REAL_OUTPUT_DIR = ane.DEFAULT_OUTPUT_DIR
REAL_INPUT = ane.DEFAULT_INPUT_FILE


def synthetic_rows() -> list[dict[str, str]]:
    names = [a + b + c for a in SYLLABLES for b in SYLLABLES for c in SYLLABLES][:100]
    return [
        {
            "id": f"AV{i + 1:03d}",
            "condition": CONDITIONS[i % 5],
            "generated_name": names[i],
            "naturalidade_1a5": "", "adequacao_categoria_1a5": "",
            "grafia_1a5": "", "observacoes": "",
        }
        for i in range(100)
    ]


def synthetic_key() -> dict[str, str]:
    """Modelo X nos blocos (i // 5) pares; 10 nomes por condicao e modelo."""
    return {
        f"AV{i + 1:03d}": "modelo_X" if (i // 5) % 2 == 0 else "modelo_Y"
        for i in range(100)
    }


def write_input(path: Path, rows: list[dict[str, str]]) -> Path:
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=INPUT_HEADER, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture()
def env(tmp_path: Path) -> dict[str, Path]:
    key = tmp_path / "chave.json"
    key.write_text(json.dumps(synthetic_key()), encoding="utf-8")
    return {
        "input": write_input(tmp_path / "nomes.csv", synthetic_rows()),
        "key": key,
        "out": tmp_path / "auto",
    }


def run(env: dict[str, Path], **kwargs):
    return ane.run_evaluation(
        input_file=env["input"], key_file=env["key"], output_dir=env["out"],
        make_charts=False, **kwargs,
    )


def read_output_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=";"))


# ------------------------------------------------------------
# Garantias do CSV de saida
# ------------------------------------------------------------

def test_evaluates_100_names_and_preserves_ids_names_and_order(env):
    outcome = run(env)

    rows = read_output_csv(env["out"] / ane.OUTPUT_CSV)
    source = synthetic_rows()
    assert len(rows) == 100 == len(outcome.scored)
    assert [r["id"] for r in rows] == [r["id"] for r in source]
    assert [r["generated_name"] for r in rows] == [r["generated_name"] for r in source]
    assert [r["condition"] for r in rows] == [r["condition"] for r in source]


def test_scores_are_integers_between_1_and_5_without_missing_values(env):
    run(env)

    rows = read_output_csv(env["out"] / ane.OUTPUT_CSV)
    for row in rows:
        for column in ane.OUTPUT_SCORE_COLUMNS.values():
            assert row[column] != ""
            assert row[column] in {"1", "2", "3", "4", "5"}
        assert row["tipo_avaliacao"] == "automatizada"
        assert row["id"] and row["generated_name"] and row["condition"]


def test_output_columns_cannot_be_mistaken_for_human_scores(env):
    run(env)

    rows = read_output_csv(env["out"] / ane.OUTPUT_CSV)
    assert set(rows[0]) >= {
        "naturalidade_auto_1a5", "adequacao_categoria_auto_1a5", "grafia_auto_1a5",
    }
    assert "naturalidade_1a5" not in rows[0]


def test_each_model_has_50_names_and_each_condition_has_10_per_model(env):
    outcome = run(env)

    stats = outcome.results["statistics"]
    for label in ("modelo_X", "modelo_Y"):
        assert stats["by_model"][label]["n_names"] == 50
        for condition in CONDITIONS:
            assert stats["by_model_condition"][label][condition]["n_names"] == 10
    assert outcome.results["validation"]["warnings"] == []


# ------------------------------------------------------------
# Estatisticas
# ------------------------------------------------------------

def test_statistics_match_independent_recomputation(env):
    outcome = run(env)

    rows = read_output_csv(env["out"] / ane.OUTPUT_CSV)
    key = synthetic_key()
    stats = outcome.results["statistics"]
    column_of = ane.OUTPUT_SCORE_COLUMNS

    for label in ("modelo_X", "modelo_Y"):
        own = [r for r in rows if key[r["id"]] == label]
        for criterion in CRITERIA:
            values = [int(r[column_of[criterion]]) for r in own]
            block = stats["by_model"][label]["criteria"][criterion]
            assert block["n"] == len(values) == 50
            assert block["mean"] == pytest.approx(statistics.fmean(values))
            assert block["std"] == pytest.approx(statistics.stdev(values))
            assert block["min"] == min(values) and block["max"] == max(values)
            for score in range(1, 6):
                assert block["distribution"][str(score)] == values.count(score)
            assert sum(block["distribution"].values()) == 50

        overall = [
            statistics.fmean(int(r[column_of[c]]) for c in CRITERIA) for r in own
        ]
        assert stats["by_model"][label]["overall"]["mean"] == pytest.approx(
            statistics.fmean(overall)
        )

        for condition in CONDITIONS:
            sub = [r for r in own if r["condition"] == condition]
            vals = [int(r[column_of[CRITERIA[0]]]) for r in sub]
            block = stats["by_model_condition"][label][condition]["criteria"][CRITERIA[0]]
            assert block["mean"] == pytest.approx(statistics.fmean(vals))
            assert block["std"] == pytest.approx(statistics.stdev(vals))

    diff = stats["difference"]["overall_by_criterion"]["geral"]["difference"]
    expected = (
        stats["by_model"]["modelo_X"]["overall"]["mean"]
        - stats["by_model"]["modelo_Y"]["overall"]["mean"]
    )
    assert diff == pytest.approx(expected)
    assert stats["difference"]["definition"] == "modelo_X - modelo_Y"


def test_discrimination_block_is_consistent_with_distribution(env):
    outcome = run(env)

    block = outcome.results["discrimination"]
    stats = outcome.results["statistics"]
    for criterion in CRITERIA:
        total = {s: 0 for s in range(1, 6)}
        for label in stats["models"]:
            dist = stats["by_model"][label]["criteria"][criterion]["distribution"]
            for score in range(1, 6):
                total[score] += dist[str(score)]
        modal = block[criterion]["modal_score"]
        assert block[criterion]["modal_share"] == pytest.approx(total[modal] / 100)
        assert block[criterion]["limited_discrimination"] == (total[modal] >= 80)
    report = (env["out"] / ane.OUTPUT_REPORT).read_text(encoding="utf-8")
    assert "Poder de discriminação" in report
    assert "| biblico\\|masculino |" in report  # '|' escapado nas tabelas
    for line in report.splitlines():
        if line.startswith("| biblico") or line.startswith("| brasileiro"):
            assert line.replace("\\|", "").count("|") == 9


def test_statistics_with_known_scores(env, monkeypatch):
    """Com notas conhecidas (modelo X: 4/3/5, Y: 2/3/4) as contas fecham."""
    key = synthetic_key()

    def fake(name: str, condition: str) -> ane.NameScore:
        index = ane_names.index(name)
        x = key[f"AV{index + 1:03d}"] == "modelo_X"
        scores = (
            {CRITERIA[0]: 4, CRITERIA[1]: 3, CRITERIA[2]: 5}
            if x else {CRITERIA[0]: 2, CRITERIA[1]: 3, CRITERIA[2]: 4}
        )
        return ane.NameScore(scores=scores, raw={c: float(v) for c, v in scores.items()}, flags=())

    ane_names = [r["generated_name"] for r in synthetic_rows()]
    monkeypatch.setattr(ane, "evaluate_name", fake)

    stats = run(env).results["statistics"]

    assert stats["by_model"]["modelo_X"]["overall"]["mean"] == pytest.approx(4.0)
    assert stats["by_model"]["modelo_Y"]["overall"]["mean"] == pytest.approx(3.0)
    assert stats["by_model"]["modelo_X"]["criteria"][CRITERIA[0]]["std"] == pytest.approx(0.0)
    assert stats["difference"]["overall_by_criterion"][CRITERIA[0]]["difference"] == pytest.approx(2.0)
    assert stats["difference"]["overall_by_criterion"]["geral"]["difference"] == pytest.approx(1.0)


# ------------------------------------------------------------
# Metodo: determinismo, ausencia de vies e ordem das etapas
# ------------------------------------------------------------

def test_scoring_is_deterministic(env, tmp_path):
    run(env)
    first = (env["out"] / ane.OUTPUT_CSV).read_bytes()

    second_env = dict(env, out=tmp_path / "auto2")
    run(second_env)

    assert (second_env["out"] / ane.OUTPUT_CSV).read_bytes() == first


def test_score_depends_only_on_name_and_condition():
    a = ane.evaluate_name("marina", "brasileiro|popular")
    b = ane.evaluate_name("marina", "brasileiro|popular")
    assert a == b
    assert ane.evaluate_name("MARINA ", "brasileiro|popular") == a


def test_unknown_condition_is_rejected():
    with pytest.raises(ValueError):
        ane.evaluate_name("maria", "inventada")


def test_plausible_names_score_above_gibberish_on_every_criterion():
    good = ane.evaluate_name("rafael", "brasileiro|popular").scores
    bad = ane.evaluate_name("qxzvkjw", "brasileiro|popular").scores
    for criterion in CRITERIA:
        assert good[criterion] > bad[criterion]
        assert 1 <= bad[criterion] <= good[criterion] <= 5


@pytest.mark.parametrize("name", ["", "a", "aaa", "bcdfgh", "aeiouaeiou", "ab--cd", "x" * 40])
@pytest.mark.parametrize("condition", CONDITIONS)
def test_scores_stay_within_scale_for_odd_inputs(name, condition):
    scores = ane.evaluate_name(name, condition).scores
    assert set(scores) == set(CRITERIA)
    assert all(isinstance(v, int) and 1 <= v <= 5 for v in scores.values())


def test_gender_cue_is_symmetric_across_biblical_conditions():
    masc = ane.evaluate_name("jonas", "biblico|masculino").scores[CRITERIA[1]]
    masc_in_fem = ane.evaluate_name("jonas", "biblico|feminino").scores[CRITERIA[1]]
    fem = ane.evaluate_name("rahana", "biblico|feminino").scores[CRITERIA[1]]
    fem_in_masc = ane.evaluate_name("rahana", "biblico|masculino").scores[CRITERIA[1]]
    assert masc > masc_in_fem
    assert fem > fem_in_masc


def test_scores_csv_is_written_before_the_key_is_read(env):
    env["key"].unlink()

    with pytest.raises(AnalysisError):
        run(env)

    rows = read_output_csv(env["out"] / ane.OUTPUT_CSV)
    assert len(rows) == 100
    assert not (env["out"] / ane.OUTPUT_JSON).exists()


def test_scores_only_never_reads_the_key(env):
    env["key"].unlink()

    outcome = run(env, scores_only=True)

    assert outcome.results is None
    assert (env["out"] / ane.OUTPUT_CSV).exists()
    assert not (env["out"] / ane.OUTPUT_JSON).exists()


def test_outputs_do_not_expose_the_id_to_model_mapping(env):
    run(env)

    csv_text = (env["out"] / ane.OUTPUT_CSV).read_text(encoding="utf-8-sig")
    json_text = (env["out"] / ane.OUTPUT_JSON).read_text(encoding="utf-8")
    report_text = (env["out"] / ane.OUTPUT_REPORT).read_text(encoding="utf-8")

    assert "modelo_X" not in csv_text and "modelo_Y" not in csv_text
    for text in (json_text, report_text):
        assert "AV001" not in text and "AV050" not in text
    assert "NÃO são avaliação humana" in report_text
    assert "não declara" in report_text.lower() or "sem declarar vencedor" in report_text.lower()
    assert json.loads(json_text)["evaluation_type"] == "automatizada"


def test_inputs_are_not_modified(env):
    before = (
        hashlib.sha256(env["input"].read_bytes()).hexdigest(),
        hashlib.sha256(env["key"].read_bytes()).hexdigest(),
    )

    run(env)

    after = (
        hashlib.sha256(env["input"].read_bytes()).hexdigest(),
        hashlib.sha256(env["key"].read_bytes()).hexdigest(),
    )
    assert before == after


# ------------------------------------------------------------
# Entradas invalidas e protecao de resultados
# ------------------------------------------------------------

def test_fewer_than_100_names_is_rejected(env):
    write_input(env["input"], synthetic_rows()[:99])

    with pytest.raises(AnalysisError) as exc:
        run(env)

    assert any("exatamente 100" in p for p in exc.value.problems)
    assert not env["out"].exists()


def test_duplicate_ids_and_unknown_conditions_are_rejected(env):
    rows = synthetic_rows()
    rows[1]["id"] = rows[0]["id"]
    rows[2]["condition"] = "inventada"
    write_input(env["input"], rows)

    with pytest.raises(AnalysisError) as exc:
        run(env)

    text = " ".join(exc.value.problems)
    assert "ID duplicado AV001" in text and "condicao desconhecida" in text


def test_existing_results_are_not_overwritten_without_flag(env):
    run(env)

    with pytest.raises(AnalysisError) as exc:
        run(env)
    assert any("--overwrite" in p for p in exc.value.problems)

    run(env, overwrite=True)


def test_charts_are_generated_when_matplotlib_is_available(env):
    pytest.importorskip("matplotlib")

    outcome = ane.run_evaluation(
        input_file=env["input"], key_file=env["key"], output_dir=env["out"],
        make_charts=True,
    )

    assert (env["out"] / ane.CHART_CRITERIA).stat().st_size > 0
    assert (env["out"] / ane.CHART_CONDITION).stat().st_size > 0
    assert len(outcome.written_files) == 5


def test_cli_returns_zero_and_nonzero(env):
    ok = ane.main([
        "--input", str(env["input"]), "--key", str(env["key"]),
        "--output-dir", str(env["out"]), "--no-charts",
    ])
    assert ok == 0
    again = ane.main([
        "--input", str(env["input"]), "--key", str(env["key"]),
        "--output-dir", str(env["out"]), "--no-charts",
    ])
    assert again == 1


# ------------------------------------------------------------
# Dados reais (somente leitura de nomes e das saidas)
# ------------------------------------------------------------

@pytest.mark.skipif(not REAL_INPUT.exists(), reason="CSV real ausente")
def test_real_names_get_valid_scores_without_touching_the_key():
    names = ane.read_names(REAL_INPUT)
    scored = ane.score_all(names)

    assert len(scored) == 100
    assert {s.id for s in scored} == {n["id"] for n in names}
    for item in scored:
        assert all(1 <= v <= 5 for v in item.score.scores.values())
    per_condition = {c: sum(1 for s in scored if s.condition == c) for c in CONDITIONS}
    assert set(per_condition.values()) == {20}


@pytest.mark.skipif(
    not (REAL_OUTPUT_DIR / ane.OUTPUT_JSON).exists(),
    reason="avaliacao automatizada real ainda nao executada",
)
def test_real_outputs_are_complete_and_balanced():
    rows = read_output_csv(REAL_OUTPUT_DIR / ane.OUTPUT_CSV)
    results = json.loads((REAL_OUTPUT_DIR / ane.OUTPUT_JSON).read_text(encoding="utf-8"))
    source = ane.read_names(REAL_INPUT)

    assert [r["id"] for r in rows] == [n["id"] for n in source]
    assert [r["generated_name"] for r in rows] == [n["generated_name"] for n in source]
    for row in rows:
        assert row["tipo_avaliacao"] == "automatizada"
        for column in ane.OUTPUT_SCORE_COLUMNS.values():
            assert row[column] in {"1", "2", "3", "4", "5"}

    stats = results["statistics"]
    assert len(stats["models"]) == 2
    for label in stats["models"]:
        assert stats["by_model"][label]["n_names"] == 50
        for condition in CONDITIONS:
            assert stats["by_model_condition"][label][condition]["n_names"] == 10
    assert results["counts"]["names_evaluated"] == 100
    assert results["validation"]["errors"] == []
