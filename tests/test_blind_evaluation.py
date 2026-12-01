"""Testes da analise da avaliacao cega.

Todos os dados sao sinteticos (gerados em ``tmp_path``). Nenhum teste le o
CSV real nem a chave privada real do projeto.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluation import analyze_blind_evaluation as abe

CONDITIONS = [
    "biblico|masculino",
    "biblico|feminino",
    "brasileiro|popular",
    "brasileiro|intermediario",
    "brasileiro|menos_comum",
]
HEADER = [
    "id", "condition", "generated_name",
    "naturalidade_1a5", "adequacao_categoria_1a5", "grafia_1a5",
    "observacoes",
]


def make_rows() -> list[dict[str, str]]:
    """100 linhas: 5 condicoes x 20 nomes; notas 4/3/5 (modelo X) e 2/3/4 (Y)."""
    rows = []
    for i in range(100):
        rows.append({
            "id": f"AV{i + 1:03d}",
            "condition": CONDITIONS[i % 5],
            "generated_name": f"nome{i:03d}",
            "naturalidade_1a5": "4" if (i // 5) % 2 == 0 else "2",
            "adequacao_categoria_1a5": "3",
            "grafia_1a5": "5" if (i // 5) % 2 == 0 else "4",
            "observacoes": "",
        })
    return rows


def make_key_mapping() -> dict[str, str]:
    """Modelo X nas linhas (i // 5) par, Y nas impares: 10 por condicao."""
    return {
        f"AV{i + 1:03d}": "modelo_X" if (i // 5) % 2 == 0 else "modelo_Y"
        for i in range(100)
    }


def write_csv(path: Path, rows: list[dict[str, str]], delimiter: str = ",") -> Path:
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADER, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_key(path: Path, mapping: dict[str, str] | None = None) -> Path:
    path.write_text(
        json.dumps(mapping if mapping is not None else make_key_mapping()),
        encoding="utf-8",
    )
    return path


@pytest.fixture()
def files(tmp_path: Path) -> dict[str, Path]:
    return {
        "csv": write_csv(tmp_path / "avaliacao.csv", make_rows()),
        "key": write_key(tmp_path / "chave.json"),
        "out": tmp_path / "results",
    }


def run(files: dict[str, Path], **kwargs):
    return abe.run_analysis(
        evaluation_file=files["csv"],
        key_file=files["key"],
        output_dir=files["out"],
        **kwargs,
    )


# ------------------------------------------------------------
# Falhas esperadas
# ------------------------------------------------------------

def test_incomplete_csv_is_rejected_and_nothing_is_written(files):
    rows = make_rows()
    rows[3]["naturalidade_1a5"] = ""
    rows[10]["grafia_1a5"] = "  "
    write_csv(files["csv"], rows)

    with pytest.raises(abe.AnalysisError) as exc:
        run(files, make_charts=False)

    text = " ".join(exc.value.problems)
    assert "AV004" in text and "naturalidade_1a5" in text
    assert "AV011" in text and "grafia_1a5" in text
    assert not files["out"].exists()


@pytest.mark.parametrize("bad", ["0", "6", "-1", "3,5", "abc", "nan"])
def test_scores_outside_range_or_invalid_are_rejected(files, bad):
    rows = make_rows()
    rows[0]["adequacao_categoria_1a5"] = bad
    write_csv(files["csv"], rows)

    with pytest.raises(abe.AnalysisError) as exc:
        run(files, make_charts=False)

    assert any("AV001" in p and "adequacao_categoria_1a5" in p for p in exc.value.problems)


def test_duplicate_ids_are_rejected(files):
    rows = make_rows()
    rows[5]["id"] = rows[4]["id"]
    write_csv(files["csv"], rows)

    with pytest.raises(abe.AnalysisError) as exc:
        run(files, make_charts=False)

    text = " ".join(exc.value.problems)
    assert "ID duplicado AV005" in text
    assert "encontrados 99" in text


def test_duplicate_names_are_rejected(files):
    rows = make_rows()
    rows[1]["generated_name"] = rows[0]["generated_name"].upper()
    write_csv(files["csv"], rows)

    with pytest.raises(abe.AnalysisError) as exc:
        run(files, make_charts=False)

    assert any("Nome duplicado" in p for p in exc.value.problems)


def test_wrong_number_of_ids_is_rejected(files):
    write_csv(files["csv"], make_rows()[:99])

    with pytest.raises(abe.AnalysisError) as exc:
        run(files, make_charts=False)

    assert any("exatamente 100 IDs" in p for p in exc.value.problems)


def test_ids_missing_from_key_are_rejected(files):
    mapping = make_key_mapping()
    del mapping["AV007"]
    del mapping["AV050"]
    write_key(files["key"], mapping)

    with pytest.raises(abe.AnalysisError) as exc:
        run(files, make_charts=False)

    text = " ".join(exc.value.problems)
    assert "ausentes na chave" in text and "AV007" in text and "AV050" in text
    assert not files["out"].exists()


def test_ids_only_in_key_are_rejected(files):
    mapping = make_key_mapping()
    mapping["AV999"] = "modelo_X"
    write_key(files["key"], mapping)

    with pytest.raises(abe.AnalysisError) as exc:
        run(files, make_charts=False)

    assert any("nao existem no CSV" in p and "AV999" in p for p in exc.value.problems)


def test_missing_key_file_is_reported(files):
    files["key"].unlink()

    with pytest.raises(abe.AnalysisError) as exc:
        run(files, make_charts=False)

    assert any("chave privada nao encontrado" in p for p in exc.value.problems)


def test_missing_evaluation_file_is_reported(files):
    files["csv"].unlink()

    with pytest.raises(abe.AnalysisError) as exc:
        run(files, make_charts=False)

    assert any("avaliacao nao encontrado" in p for p in exc.value.problems)


def test_key_is_not_opened_when_csv_is_invalid(files):
    """Com CSV incompleto, a chave (mesmo inexistente) nao e consultada."""
    rows = make_rows()
    rows[0]["grafia_1a5"] = ""
    write_csv(files["csv"], rows)
    files["key"].unlink()

    with pytest.raises(abe.AnalysisError) as exc:
        run(files, make_charts=False)

    assert not any("chave" in p.lower() for p in exc.value.problems)


def test_unrecognized_key_format_does_not_leak_content(files):
    files["key"].write_text(json.dumps({"segredo": "modelo_X"}), encoding="utf-8")

    with pytest.raises(abe.AnalysisError) as exc:
        run(files, make_charts=False)

    text = " ".join(exc.value.problems)
    assert "nao reconhecido" in text
    assert "modelo_X" not in text


def test_key_with_three_models_is_rejected(files):
    mapping = make_key_mapping()
    mapping["AV001"] = "modelo_Z"
    write_key(files["key"], mapping)

    with pytest.raises(abe.AnalysisError) as exc:
        run(files, make_charts=False)

    assert any("exatamente 2 modelos" in p for p in exc.value.problems)


# ------------------------------------------------------------
# Analise valida
# ------------------------------------------------------------

def test_valid_analysis_computes_expected_statistics(files):
    csv_hash = hashlib.sha256(files["csv"].read_bytes()).hexdigest()
    key_hash = hashlib.sha256(files["key"].read_bytes()).hexdigest()

    outcome = run(files, make_charts=False)

    # Entradas preservadas.
    assert hashlib.sha256(files["csv"].read_bytes()).hexdigest() == csv_hash
    assert hashlib.sha256(files["key"].read_bytes()).hexdigest() == key_hash

    results = json.loads((files["out"] / abe.RESULTS_JSON).read_text(encoding="utf-8"))
    assert results["status"] == "completed"
    assert results["counts"]["ratings"] == 100
    assert results["validation"]["errors"] == []
    assert results["validation"]["warnings"] == []

    stats = results["statistics"]
    assert stats["models"] == ["modelo_X", "modelo_Y"]
    x = stats["by_model"]["modelo_X"]
    y = stats["by_model"]["modelo_Y"]
    assert x["n_names"] == 50 and y["n_names"] == 50
    assert x["criteria"]["naturalidade_1a5"]["mean"] == pytest.approx(4.0)
    assert y["criteria"]["naturalidade_1a5"]["mean"] == pytest.approx(2.0)
    assert x["criteria"]["adequacao_categoria_1a5"]["std"] == pytest.approx(0.0)
    assert x["overall"]["mean"] == pytest.approx((4 + 3 + 5) / 3)
    assert y["overall"]["mean"] == pytest.approx((2 + 3 + 4) / 3)
    assert x["criteria"]["grafia_1a5"]["distribution"]["5"] == 50

    for condition in CONDITIONS:
        assert stats["by_model_condition"]["modelo_X"][condition]["n_names"] == 10
        assert stats["by_model_condition"]["modelo_Y"][condition]["n_names"] == 10

    diff = stats["difference"]
    assert diff["definition"] == "modelo_X - modelo_Y"
    assert diff["overall_by_criterion"]["naturalidade_1a5"]["difference"] == pytest.approx(2.0)
    assert diff["overall_by_criterion"]["geral"]["difference"] == pytest.approx(1.0)  # media 4,0 contra 3,0
    assert diff["overall_by_criterion"]["geral"]["approx_95ci"] is not None

    report = (files["out"] / abe.RESULTS_REPORT).read_text(encoding="utf-8")
    assert "não declara um modelo vencedor" in report
    assert "modelo_X" in report and "modelo_Y" in report
    assert (files["out"] / abe.RESULTS_JSON) in outcome.written_files


def test_semicolon_delimiter_and_comma_decimals_are_accepted(files):
    rows = make_rows()
    for row in rows:
        row["naturalidade_1a5"] += ",0"
    write_csv(files["csv"], rows, delimiter=";")

    outcome = run(files, make_charts=False)

    assert outcome.results["inputs"]["csv_delimiter"] == ";"
    x = outcome.results["statistics"]["by_model"]["modelo_X"]
    assert x["criteria"]["naturalidade_1a5"]["mean"] == pytest.approx(4.0)


def test_key_in_record_list_format_is_supported(files):
    records = [
        {"id": item_id, "model_name": label}
        for item_id, label in make_key_mapping().items()
    ]
    files["key"].write_text(json.dumps({"mapping": records}), encoding="utf-8")

    outcome = run(files, make_charts=False)

    assert outcome.results["statistics"]["models"] == ["modelo_X", "modelo_Y"]


def test_key_grouped_by_model_is_supported(files):
    grouped: dict[str, list[str]] = {}
    for item_id, label in make_key_mapping().items():
        grouped.setdefault(label, []).append(item_id)
    write_key(files["key"], grouped)  # type: ignore[arg-type]

    outcome = run(files, make_charts=False)

    assert outcome.results["statistics"]["by_model"]["modelo_Y"]["n_names"] == 50


def test_observations_are_optional(files):
    rows = make_rows()
    rows[0]["observacoes"] = "parece nome real"
    write_csv(files["csv"], rows)

    outcome = run(files, make_charts=False)

    assert outcome.results["counts"]["rows_with_observations"] == 1


def test_existing_results_are_not_overwritten_without_flag(files):
    run(files, make_charts=False)

    with pytest.raises(abe.AnalysisError) as exc:
        run(files, make_charts=False)
    assert any("--overwrite" in p for p in exc.value.problems)

    run(files, make_charts=False, overwrite=True)


def test_charts_are_generated_when_matplotlib_is_available(files):
    pytest.importorskip("matplotlib")

    outcome = run(files, make_charts=True)

    assert (files["out"] / abe.CHART_CRITERIA).stat().st_size > 0
    assert (files["out"] / abe.CHART_CONDITION).stat().st_size > 0
    assert len(outcome.written_files) == 4


def test_cli_returns_nonzero_and_writes_nothing_on_incomplete_csv(files, capsys):
    rows = make_rows()
    rows[0]["grafia_1a5"] = ""
    write_csv(files["csv"], rows)

    code = abe.main([
        "--evaluation", str(files["csv"]),
        "--key", str(files["key"]),
        "--output-dir", str(files["out"]),
    ])

    assert code == 1
    assert "ANALISE NAO CONCLUIDA" in capsys.readouterr().err
    assert not files["out"].exists()


def test_cli_returns_zero_on_valid_data(files):
    code = abe.main([
        "--evaluation", str(files["csv"]),
        "--key", str(files["key"]),
        "--output-dir", str(files["out"]),
        "--no-charts",
    ])

    assert code == 0
    assert (files["out"] / abe.RESULTS_JSON).exists()
