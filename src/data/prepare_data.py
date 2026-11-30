from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd


# ============================================================
# 1. CONFIGURAÇÕES
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
CURATED_DIR = ROOT_DIR / "data" / "curated"
METRICS_DIR = ROOT_DIR / "reports" / "metrics"

BIBLE_FILE = RAW_DIR / "theographic_people.json"
IBGE_FILE = RAW_DIR / "ibge_name_ranking.parquet"

SEED = 42

POPULAR_MIN = 95
INTERMEDIATE_MIN = 35


# ============================================================
# 2. NORMALIZAÇÃO
# ============================================================

def normalize_name(value: object) -> str:
    """Normaliza o texto sem remover caracteres válidos."""

    if pd.isna(value):
        return ""

    name = unicodedata.normalize("NFC", str(value))
    name = " ".join(name.strip().split())

    return name.casefold()


# ============================================================
# 3. EXTRAÇÃO DOS NOMES BÍBLICOS
# ============================================================

def extract_biblical_name(value: object) -> str:
    """
    Extrai o primeiro nome pessoal da descrição Theographic.

    Exemplos:
    Mary (Mother of Jesus) -> mary
    Mary Magdalene -> mary
    John the Baptist -> john

    Retorna string vazia para descrições e entidades
    que não representam nomes pessoais adequados.
    """

    text = normalize_name(value)

    if not text:
        return ""

    # Remove qualificadores e explicações entre parênteses.
    text = text.split("(", maxsplit=1)[0].strip()

    # Exclui descrições que não possuem nome pessoal.
    if text.startswith("mother of "):
        return ""

    # Exclui um título e uma entidade não humana.
    if text == "pharaoh":
        return ""

    if text == "holy spirit":
        return ""

    # Para este projeto, utilizaremos apenas o primeiro nome.
    first_name = re.split(r"\s+", text, maxsplit=1)[0]

    return normalize_name(first_name)


def prepare_biblical_names() -> tuple[pd.DataFrame, dict]:

    print("\n[1/5] Preparando nomes bíblicos...")

    if not BIBLE_FILE.exists():
        raise FileNotFoundError(BIBLE_FILE)

    with open(BIBLE_FILE, encoding="utf-8") as file:
        biblical_data = json.load(file)

    people = pd.DataFrame(biblical_data["people"])

    # Mantém apenas registros marcados como nomes próprios.
    people = people[
        people["isProperName"].eq(True)
    ].copy()

    original_count = len(people)

    gender_mapping = {
        "male": "masculino",
        "female": "feminino",
    }

    people["profile"] = (
        people["gender"]
        .astype("string")
        .str.strip()
        .str.casefold()
        .map(gender_mapping)
    )

    # Extrai o nome pessoal.
    people["name"] = people["name"].apply(
        extract_biblical_name
    )

    # Exclui registros sem nome ou gênero reconhecido.
    people = people[
        people["name"].ne("")
        & people["profile"].notna()
    ].copy()

    valid_before_dedup = len(people)

    # Preserva o mesmo nome quando aparece em gêneros diferentes.
    people = people.drop_duplicates(
        subset=["name", "profile"],
        keep="first"
    )

    people["theme"] = "biblico"
    people["source"] = "theographic"
    people["frequency"] = pd.NA
    people["rank"] = pd.NA

    columns = [
        "theme",
        "profile",
        "name",
        "source",
        "frequency",
        "rank",
    ]

    result = people[columns].copy()

    stats = {
        "original_proper_name_records": original_count,
        "excluded_non_personal_records": (
            original_count - valid_before_dedup
        ),
        "duplicates_removed": (
            valid_before_dedup - len(result)
        ),
        "final_records": len(result),
    }

    print("Registros próprios originais:", original_count)
    print(
        "Registros não pessoais excluídos:",
        stats["excluded_non_personal_records"]
    )
    print("Duplicatas removidas:", stats["duplicates_removed"])
    print("Nomes bíblicos finais:", len(result))

    print("\nDistribuição por gênero:")
    print(result["profile"].value_counts().to_string())

    return result, stats


# ============================================================
# 4. PREPARAÇÃO DOS NOMES BRASILEIROS
# ============================================================

def prepare_brazilian_names() -> pd.DataFrame:

    print("\n[2/5] Preparando nomes brasileiros...")

    if not IBGE_FILE.exists():
        raise FileNotFoundError(IBGE_FILE)

    ibge = pd.read_parquet(IBGE_FILE)

    # Exclui sobrenomes.
    names = ibge[
        ibge["name_type"].eq("given")
    ].copy()

    names["name"] = names["name_text"].apply(normalize_name)

    names["frequency"] = pd.to_numeric(
        names["frequency"],
        errors="coerce"
    )

    names["rank"] = pd.to_numeric(
        names["rank"],
        errors="coerce"
    )

    names = names[
        names["name"].ne("")
        & names["frequency"].notna()
        & names["rank"].notna()
    ].copy()

    # Classificação por frequência observada.
    names["profile"] = "menos_comum"

    names.loc[
        names["frequency"] >= POPULAR_MIN,
        "profile"
    ] = "popular"

    names.loc[
        (names["frequency"] >= INTERMEDIATE_MIN)
        & (names["frequency"] < POPULAR_MIN),
        "profile"
    ] = "intermediario"

    names["theme"] = "brasileiro"
    names["source"] = "ibge_censo_2022"

    # A base já possui nomes únicos.
    # A deduplicação protege contra mudanças futuras na fonte.
    names = names.drop_duplicates(
        subset=["name"],
        keep="first"
    )

    columns = [
        "theme",
        "profile",
        "name",
        "source",
        "frequency",
        "rank",
    ]

    result = names[columns].copy()

    print("Nomes brasileiros preparados:", len(result))

    print("\nDistribuição por perfil:")
    print(result["profile"].value_counts().to_string())

    # Verifica que os nomes curtos legítimos foram preservados.
    for special_name in ["na", "nan"]:
        present = result["name"].eq(special_name).sum()
        print(f"Nome '{special_name}' preservado: {present}")

    return result


# ============================================================
# 5. DIVISÃO REPRODUTÍVEL DOS DADOS
# ============================================================

def assign_split(name: str) -> str:
    """
    Distribuição aproximada:
    80% treino, 10% validação e 10% teste.

    Todos os registros de um mesmo nome ficam no mesmo conjunto.
    """

    value = f"{SEED}:{name}".encode("utf-8")

    digest = hashlib.sha256(value).hexdigest()

    bucket = int(digest[:8], 16) % 100

    if bucket < 80:
        return "train"

    if bucket < 90:
        return "validation"

    return "test"


# ============================================================
# 6. EXECUÇÃO DO PIPELINE
# ============================================================

def main() -> None:

    print("=" * 60)
    print("GERADOR CONDICIONAL DE NOMES")
    print("PIPELINE REVISADO DE PREPARAÇÃO DE DADOS")
    print("=" * 60)

    biblical, biblical_stats = prepare_biblical_names()

    brazilian = prepare_brazilian_names()

    print("\n[3/5] Unificando os datasets...")

    dataset = pd.concat(
        [biblical, brazilian],
        ignore_index=True
    )

    # Todos os nomes já estão normalizados.
    dataset["name_key"] = dataset["name"]

    dataset = dataset.sort_values(
        ["theme", "profile", "name_key", "source"]
    ).reset_index(drop=True)

    if dataset["name"].isna().any():
        raise ValueError("O dataset contém nomes ausentes.")

    if dataset["name"].eq("").any():
        raise ValueError("O dataset contém nomes vazios.")

    print("Total de registros:", len(dataset))
    print("Nomes distintos:", dataset["name_key"].nunique())

    print("\n[4/5] Separando os conjuntos...")

    split_mapping = {
        name: assign_split(name)
        for name in dataset["name_key"].unique()
    }

    dataset["split"] = dataset["name_key"].map(split_mapping)

    # Verificação de vazamento.
    split_conflicts = (
        dataset.groupby("name_key")["split"]
        .nunique()
        .max()
    )

    if split_conflicts != 1:
        raise RuntimeError("Vazamento entre os conjuntos.")

    # Criação dos diretórios.
    for directory in [
        PROCESSED_DIR,
        CURATED_DIR,
        METRICS_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    # Dataset completo: CSV e Parquet.
    dataset.to_csv(
        PROCESSED_DIR / "names_processed.csv",
        index=False,
        encoding="utf-8"
    )

    dataset.to_parquet(
        PROCESSED_DIR / "names_processed.parquet",
        index=False
    )

    # Conjuntos individuais: CSV e Parquet.
    for split_name in ["train", "validation", "test"]:

        subset = dataset[
            dataset["split"] == split_name
        ].copy()

        subset.to_csv(
            CURATED_DIR / f"names_{split_name}.csv",
            index=False,
            encoding="utf-8"
        )

        subset.to_parquet(
            CURATED_DIR / f"names_{split_name}.parquet",
            index=False
        )

    # ========================================================
    # 7. RELATÓRIO DE QUALIDADE
    # ========================================================

    print("\n[5/5] Gerando relatório de qualidade...")

    distribution = (
        dataset.groupby(
            ["theme", "profile", "split"],
            observed=True
        )
        .size()
        .unstack(fill_value=0)
    )

    print("\n===== DISTRIBUIÇÃO POR TEMA E PERFIL =====")
    print(distribution.to_string())

    split_counts = dataset["split"].value_counts()

    print("\n===== DISTRIBUIÇÃO DOS CONJUNTOS =====")

    for split_name in ["train", "validation", "test"]:

        total = int(split_counts.get(split_name, 0))

        percentage = total / len(dataset) * 100

        print(
            f"{split_name:12s}: "
            f"{total:7d} registros ({percentage:.2f}%)"
        )

    summary = {
        "seed": SEED,
        "split_method": (
            "SHA-256 agrupado por nome normalizado, "
            "com proporções aproximadas de 80/10/10"
        ),
        "total_records": int(len(dataset)),
        "unique_names": int(dataset["name_key"].nunique()),
        "sources": {
            "theographic": int(len(biblical)),
            "ibge": int(len(brazilian)),
        },
        "theographic_cleaning": biblical_stats,
        "split_distribution": {
            key: int(value)
            for key, value in split_counts.items()
        },
        "ibge_frequency_thresholds": {
            "popular": "frequency >= 95",
            "intermediario": "35 <= frequency < 95",
            "menos_comum": "frequency < 35",
        },
        "special_ibge_names_preserved": ["na", "nan"],
        "no_name_leakage": True,
    }

    summary_file = METRICS_DIR / "dataset_summary.json"

    with open(
        summary_file,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n===== ARQUIVOS GERADOS =====")

    print(PROCESSED_DIR / "names_processed.parquet")

    for split_name in ["train", "validation", "test"]:
        print(CURATED_DIR / f"names_{split_name}.parquet")

    print(summary_file)

    print("\nPipeline revisado concluído com sucesso!")


if __name__ == "__main__":
    main()
