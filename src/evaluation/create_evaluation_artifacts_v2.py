from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

METRICS_DIR = ROOT / "reports" / "metrics"
EXPERIMENTS_DIR = METRICS_DIR / "experiments_v2"
FIGURES_DIR = ROOT / "reports" / "figures"

TRAIN_FILE = ROOT / "data" / "curated" / "names_train.parquet"
GENERATION_FILE = METRICS_DIR / "qualitative_generation_v2.json"

REPORT_FILE = ROOT / "reports" / "qualitative_analysis_v2.md"
SUMMARY_FILE = METRICS_DIR / "qualitative_analysis_summary_v2.json"

EXPERIMENTS = [
    ("lr_1e-2_v2", "0.01"),
    ("lr_1e-3_v2", "0.001"),
    ("lr_1e-4_v2", "0.0001"),
]

NOTES = {
    "ahiman": (
        "plausible",
        "Forma coerente com um nome biblico; origem e autenticidade "
        "nao foram verificadas externamente."
    ),
    "mahana": (
        "condition_mismatch",
        "Correspondencia exata no treino, mas pertence a brasileiro/intermediario, "
        "nao a biblico/masculino."
    ),
    "abah": (
        "uncertain",
        "Forma curta que pode parecer fragmento; associacao biblica nao confirmada."
    ),
    "jaram": (
        "uncertain",
        "Sonoridade possivel como nome proprio, mas adequacao biblica nao confirmada."
    ),
    "hiaherier": (
        "artificial",
        "Sequencia longa e pouco natural na leitura; forte indicio de combinacao artificial."
    ),
    "hatrah": (
        "uncertain",
        "Forma possivel, mas nao ha confirmacao de adequacao ao perfil biblico feminino."
    ),
    "berah": (
        "uncertain",
        "Forma curta com aparencia de nome, mas origem e naturalidade nao verificadas."
    ),
    "zaah": (
        "artificial",
        "Forma muito curta e pouco informativa; pode ser percebida como fragmento."
    ),
    "zeluh": (
        "artificial",
        "Grafia e sonoridade incomuns; baixa plausibilidade aparente."
    ),
    "rezel": (
        "uncertain",
        "Forma relativamente plausivel, mas sem confirmacao de origem ou categoria."
    ),
    "joene": (
        "plausible",
        "Forma possivel em contexto brasileiro; nao foi encontrada no conjunto de treino."
    ),
    "loriceley": (
        "artificial",
        "Forma longa, com combinacao de segmentos pouco natural."
    ),
    "marian": (
        "training_match_correct_condition",
        "Correspondencia exata no treino e na categoria brasileiro/popular."
    ),
    "denilla": (
        "uncertain",
        "Forma possivel como nome proprio, mas nao verificada em fonte externa."
    ),
    "livane": (
        "training_match_correct_condition",
        "Correspondencia exata no treino e na categoria brasileiro/popular."
    ),
    "jonarda": (
        "uncertain",
        "Forma possivel, mas a adequacao a categoria intermediario nao foi comprovada."
    ),
    "jamison": (
        "condition_mismatch",
        "Correspondencia exata no treino, mas a categoria registrada e brasileiro/popular."
    ),
    "martana": (
        "uncertain",
        "Combinacao fonetica possivel, mas naturalidade e categoria nao verificadas."
    ),
    "laisa": (
        "condition_mismatch",
        "Correspondencia exata no treino, mas a categoria registrada e brasileiro/popular."
    ),
    "romari": (
        "condition_mismatch",
        "Correspondencia exata no treino, mas a categoria registrada e brasileiro/popular."
    ),
    "laudenilson": (
        "condition_mismatch",
        "Correspondencia exata no treino, mas a categoria registrada e brasileiro/popular."
    ),
    "eneildes": (
        "condition_mismatch",
        "Correspondencia exata no treino, mas pertence a brasileiro/intermediario."
    ),
    "lourice": (
        "condition_mismatch",
        "Correspondencia exata no treino, mas a categoria registrada e brasileiro/popular."
    ),
    "rivonara": (
        "uncertain",
        "Forma possivel, mas nao encontrada no treino nem validada externamente."
    ),
    "denia": (
        "condition_mismatch",
        "Correspondencia exata no treino, mas a categoria registrada e brasileiro/popular."
    ),
}


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def normalize(value: str) -> str:
    value = unicodedata.normalize("NFC", str(value))
    return " ".join(value.strip().split()).casefold()


def create_charts() -> list[str]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    histories = {}

    for experiment_name, label in EXPERIMENTS:
        path = (
            EXPERIMENTS_DIR
            / f"transformer_{experiment_name}.json"
        )
        result = read_json(path)

        if len(result["history"]) != 12:
            raise ValueError(
                f"Expected 12 epochs in {experiment_name}"
            )

        histories[label] = result["history"]

    created = []

    # Chart 1: validation macro loss.
    plt.figure(figsize=(10, 6))

    for learning_rate, history in histories.items():
        epochs = [item["epoch"] for item in history]
        losses = [
            item["validation_macro_loss"]
            for item in history
        ]

        plt.plot(
            epochs,
            losses,
            marker="o",
            label=f"Learning rate = {learning_rate}",
        )

    plt.title("Validation Macro Loss - Learning Rate Comparison")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Macro Loss")
    plt.xticks(range(1, 13))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    path = FIGURES_DIR / "lr_v2_validation_macro_loss.png"
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    created.append(path.relative_to(ROOT).as_posix())

    # Chart 2: training balanced loss.
    plt.figure(figsize=(10, 6))

    for learning_rate, history in histories.items():
        epochs = [item["epoch"] for item in history]
        losses = [
            item["train_balanced_loss"]
            for item in history
        ]

        plt.plot(
            epochs,
            losses,
            marker="o",
            label=f"Learning rate = {learning_rate}",
        )

    plt.title("Training Balanced Loss - Learning Rate Comparison")
    plt.xlabel("Epoch")
    plt.ylabel("Training Balanced Loss")
    plt.xticks(range(1, 13))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    path = FIGURES_DIR / "lr_v2_training_balanced_loss.png"
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    created.append(path.relative_to(ROOT).as_posix())

    # Chart 3: best validation loss.
    comparison = read_json(
        EXPERIMENTS_DIR / "lr_comparison_v2.json"
    )

    ranking = comparison["ranking"]

    labels = [
        f"LR={item['learning_rate']}"
        for item in ranking
    ]
    values = [
        item["best_validation_macro_loss"]
        for item in ranking
    ]

    plt.figure(figsize=(9, 5))
    bars = plt.bar(labels, values)

    plt.title("Best Validation Macro Loss")
    plt.xlabel("Learning Rate")
    plt.ylabel("Validation Macro Loss")
    plt.grid(axis="y", alpha=0.3)

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.4f}",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()

    path = FIGURES_DIR / "lr_v2_best_validation_comparison.png"
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    created.append(path.relative_to(ROOT).as_posix())

    return created


def create_qualitative_report() -> dict:
    generation = read_json(GENERATION_FILE)
    train = pd.read_parquet(TRAIN_FILE)

    train["_normalized"] = train["name"].map(normalize)

    train_lookup = {}

    for _, row in train.iterrows():
        train_lookup[row["_normalized"]] = {
            "theme": str(row["theme"]),
            "profile": str(row["profile"]),
            "source": str(row["source"]),
            "frequency": (
                None if pd.isna(row["frequency"])
                else float(row["frequency"])
            ),
        }

    samples = generation["samples"]

    reviewed = []

    for sample in samples:
        name = sample["generated_name"]
        normalized = normalize(name)
        condition = sample["condition"]

        theme, profile = condition.split("|")

        training_record = train_lookup.get(normalized)

        same_condition = False

        if training_record:
            same_condition = (
                training_record["theme"] == theme
                and training_record["profile"] == profile
            )

        rating, note = NOTES.get(
            normalized,
            (
                "uncertain",
                "Aparencia superficial nao permite confirmar a autenticidade."
            ),
        )

        reviewed.append({
            "condition": condition,
            "generated_name": name,
            "exact_match_in_training": training_record is not None,
            "training_category": (
                (
                    training_record["theme"]
                    + "|"
                    + training_record["profile"]
                )
                if training_record else None
            ),
            "same_condition_as_training": same_condition,
            "qualitative_rating": rating,
            "review_note": note,
        })

    total = len(reviewed)
    exact_matches = sum(
        item["exact_match_in_training"] for item in reviewed
    )
    same_condition_matches = sum(
        item["same_condition_as_training"] for item in reviewed
    )
    duplicates = generation["summary"][
        "duplicates_in_generated_samples"
    ]

    by_condition = {}

    for condition in sorted({item["condition"] for item in reviewed}):
        subset = [
            item for item in reviewed
            if item["condition"] == condition
        ]

        by_condition[condition] = {
            "generated": len(subset),
            "exact_matches_in_training": sum(
                item["exact_match_in_training"]
                for item in subset
            ),
            "same_condition_matches": sum(
                item["same_condition_as_training"]
                for item in subset
            ),
        }

    condition_mismatches = [
        item for item in reviewed
        if item["exact_match_in_training"]
        and not item["same_condition_as_training"]
    ]

    artificial = [
        item for item in reviewed
        if item["qualitative_rating"] == "artificial"
    ]

    summary = {
        "checkpoint": generation["checkpoint"],
        "checkpoint_epoch": generation["checkpoint_epoch"],
        "validation_macro_loss": generation["validation_macro_loss"],
        "total_generated": total,
        "exact_matches_in_training": exact_matches,
        "exact_match_rate": exact_matches / total,
        "matches_in_same_condition": same_condition_matches,
        "same_condition_match_rate": same_condition_matches / total,
        "condition_mismatches": len(condition_mismatches),
        "generated_duplicates": duplicates,
        "artificial_looking_samples": len(artificial),
        "test_dataset_loaded": False,
        "per_condition": by_condition,
        "samples": reviewed,
        "assessment_limitations": [
            "A avaliacao visual da naturalidade e subjetiva.",
            "A correspondencia com o treino identifica repeticao exata, nao prova memorizacao indevida.",
            "Um nome ausente no treino nao e automaticamente um nome real.",
            "As categorias registradas no dataset sao usadas como referencia da condicao.",
            "Nao houve consulta ao conjunto de teste."
        ],
    }

    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_FILE.write_text(
        json.dumps(summary, ensure_ascii=True, indent=4),
        encoding="utf-8",
    )

    lines = [
        "# Avaliacao qualitativa do gerador - Versao 2",
        "",
        "## Configuracao",
        "",
        f"- Checkpoint: `{generation['checkpoint']}`",
        f"- Epoca selecionada: {generation['checkpoint_epoch']}",
        f"- Validation macro loss: {generation['validation_macro_loss']:.6f}",
        f"- Amostras geradas: {total}",
        "- Cinco condicoes, cinco nomes por condicao.",
        "- Conjunto de teste nao foi carregado.",
        "",
        "## Indicadores",
        "",
        "| Indicador | Resultado |",
        "|---|---:|",
        f"| Correspondencias exatas com o treino | {exact_matches}/{total} ({exact_matches / total:.1%}) |",
        f"| Correspondencias na mesma categoria | {same_condition_matches}/{total} ({same_condition_matches / total:.1%}) |",
        f"| Correspondencias em outra categoria | {len(condition_mismatches)} |",
        f"| Repeticoes entre as 25 geracoes | {duplicates} |",
        f"| Aparencia artificial na revisao | {len(artificial)} |",
        "",
        "Correspondencia exata com o treino nao significa, isoladamente, "
        "vazamento entre treino e teste. Neste caso, e um sinal de "
        "reproducao de exemplos vistos durante o treinamento.",
        "",
        "## Resultados por condicao",
        "",
        "| Condicao | Gerados | Match no treino | Match na mesma categoria |",
        "|---|---:|---:|---:|",
    ]

    for condition, data in by_condition.items():
        label = condition.replace("|", " / ")
        lines.append(
            f"| {label} | {data['generated']} | "
            f"{data['exact_matches_in_training']} | "
            f"{data['same_condition_matches']} |"
        )

    lines.extend([
        "",
        "## Revisao dos 25 nomes",
        "",
        "| Condicao solicitada | Nome | Encontrado no treino | Categoria no treino | Avaliacao |",
        "|---|---|---|---|---|",
    ])

    for item in reviewed:
        condition = item["condition"].replace("|", " / ")
        category = (
            item["training_category"].replace("|", " / ")
            if item["training_category"] else "-"
        )
        lines.append(
            f"| {condition} | {item['generated_name']} | "
            f"{'Sim' if item['exact_match_in_training'] else 'Nao'} | "
            f"{category} | {item['qualitative_rating']} |"
        )

    lines.extend([
        "",
        "## Analise de casos problematicos",
        "",
        "A revisao abaixo e qualitativa e baseada na aparencia das formas "
        "geradas e na categoria registrada no conjunto de treino. "
        "Ela nao comprova a origem ou autenticidade dos nomes.",
        "",
    ])

    for index, item in enumerate(
        condition_mismatches + artificial,
        start=1,
    ):
        lines.append(
            f"{index}. **{item['generated_name']}** "
            f"({item['condition'].replace('|', ' / ')}): "
            f"{item['review_note']}"
        )

    lines.extend([
        "",
        "## Interpretacao",
        "",
        f"O modelo reproduziu exatamente {exact_matches} dos "
        f"{total} nomes gerados que estavam presentes no treino. "
        f"Somente {same_condition_matches} geracoes corresponderam "
        "a nomes associados a mesma categoria solicitada.",
        "",
        "O resultado indica que o modelo aprendeu padroes de nomes, "
        "mas ainda apresenta dificuldade em separar as condicoes. "
        "A categoria de destino deve ser tratada como uma solicitacao "
        "probabilistica, nao como uma garantia.",
        "",
        "A avaliacao foi feita com uma pequena amostra de 25 geracoes "
        "e uma unica configuracao de amostragem. Ela nao permite "
        "generalizar a qualidade de todas as geracoes.",
        "",
        "## Limitacoes",
        "",
        "- A naturalidade foi avaliada visualmente, sem avaliadores externos.",
        "- Nomes ausentes no treino nao foram validados em registros oficiais.",
        "- Correspondencia exata nao demonstra, por si so, memorizacao indevida.",
        "- Uma unica semente de treinamento foi utilizada.",
        "- O conjunto de teste permaneceu fora desta analise.",
        "",
    ])

    REPORT_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    return summary


def main() -> None:
    print("===== GENERATING TRAINING CHARTS =====")
    figures = create_charts()

    print("\n===== CREATING QUALITATIVE REPORT =====")
    summary = create_qualitative_report()

    print("\n===== OUTPUTS =====")

    for figure in figures:
        print("Chart:", figure)

    print("Report:", REPORT_FILE.relative_to(ROOT))
    print("Summary:", SUMMARY_FILE.relative_to(ROOT))

    print("\n===== QUALITATIVE SUMMARY =====")
    print("Generated:", summary["total_generated"])
    print("Training matches:", summary["exact_matches_in_training"])
    print("Same category matches:", summary["matches_in_same_condition"])
    print("Condition mismatches:", summary["condition_mismatches"])
    print("Generated duplicates:", summary["generated_duplicates"])
    print("Test dataset loaded: NO")


if __name__ == "__main__":
    main()
