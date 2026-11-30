from __future__ import annotations

import hashlib
import json
import sys
import unicodedata
from collections import Counter
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.inference import NameGenerator


CHECKPOINT = (
    ROOT / "models" / "experiments_v2"
    / "transformer_lr_1e-3_v2.pt"
)
TOKENIZER = ROOT / "data" / "processed" / "tokenizer.json"
TRAIN_DATA = ROOT / "data" / "curated" / "names_train.parquet"

OUTPUT = (
    ROOT / "reports" / "metrics"
    / "qualitative_generation_v2.json"
)

CONDITIONS = [
    "biblico|masculino",
    "biblico|feminino",
    "brasileiro|popular",
    "brasileiro|intermediario",
    "brasileiro|menos_comum",
]

SAMPLES_PER_CONDITION = 5
TEMPERATURE = 0.8
TOP_K = 8
MAX_NEW_TOKENS = 20
MIN_CHARS = 2
BASE_SEED = 42


def normalize_name(value: str) -> str:
    value = unicodedata.normalize("NFC", str(value))
    return " ".join(value.strip().split()).casefold()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    for path in [CHECKPOINT, TOKENIZER, TRAIN_DATA]:
        if not path.is_file():
            raise FileNotFoundError(path)

    print("Loading selected v2 checkpoint...")

    generator = NameGenerator(
        model_path=CHECKPOINT,
        tokenizer_path=TOKENIZER,
        device="cpu",
    )

    train_df = pd.read_parquet(TRAIN_DATA)

    if "name" not in train_df.columns:
        raise ValueError("Training dataset has no 'name' column.")

    training_names = {
        normalize_name(name)
        for name in train_df["name"].dropna().astype(str)
    }

    print("Checkpoint:", CHECKPOINT.name)
    print("Checkpoint epoch:", generator.checkpoint_epoch)
    print("Training names loaded:", len(training_names))
    print("Test dataset loaded: NO")

    samples = []

    for index, condition in enumerate(CONDITIONS):
        seed = BASE_SEED + index

        generated = generator.generate(
            condition=condition,
            num_names=SAMPLES_PER_CONDITION,
            temperature=TEMPERATURE,
            top_k=TOP_K,
            max_new_tokens=MAX_NEW_TOKENS,
            min_chars=MIN_CHARS,
            seed=seed,
        )

        for position, name in enumerate(generated, start=1):
            normalized = normalize_name(name)

            samples.append({
                "condition": condition,
                "sample_number": position,
                "seed": seed,
                "generated_name": name,
                "normalized_name": normalized,
                "exact_match_in_training": (
                    normalized in training_names
                ),
            })

    frequencies = Counter(
        item["normalized_name"] for item in samples
    )

    for item in samples:
        item["duplicate_in_generated_samples"] = (
            frequencies[item["normalized_name"]] > 1
        )

    exact_matches = sum(
        item["exact_match_in_training"] for item in samples
    )
    duplicates = sum(
        item["duplicate_in_generated_samples"] for item in samples
    )

    result = {
        "evaluation_date": date.today().isoformat(),
        "checkpoint": (
            CHECKPOINT.relative_to(ROOT).as_posix()
        ),
        "checkpoint_sha256": sha256_file(CHECKPOINT),
        "checkpoint_epoch": generator.checkpoint_epoch,
        "checkpoint_seed": generator.checkpoint_seed,
        "validation_macro_loss": 2.0524691200397447,
        "generation_parameters": {
            "samples_per_condition": SAMPLES_PER_CONDITION,
            "temperature": TEMPERATURE,
            "top_k": TOP_K,
            "max_new_tokens": MAX_NEW_TOKENS,
            "min_chars": MIN_CHARS,
            "base_seed": BASE_SEED,
        },
        "training_reference": {
            "file": TRAIN_DATA.relative_to(ROOT).as_posix(),
            "unique_names_loaded": len(training_names),
            "exact_match_count": exact_matches,
            "test_dataset_loaded": False,
        },
        "summary": {
            "total_generated": len(samples),
            "exact_matches_in_training": exact_matches,
            "duplicates_in_generated_samples": duplicates,
        },
        "samples": samples,
        "interpretation_note": (
            "An exact match in training indicates possible reproduction "
            "of a training example. It does not by itself establish that "
            "a generated name is invalid. Names not found in training "
            "are not automatically verified as real names."
        ),
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(result, ensure_ascii=True, indent=4),
        encoding="utf-8",
    )

    print("\n===== QUALITATIVE GENERATION =====")

    for item in samples:
        print(
            f"{item['condition']:32s} | "
            f"{item['sample_number']:02d} | "
            f"{item['generated_name']:20s} | "
            f"seen_in_train={item['exact_match_in_training']}"
        )

    print("\nTotal generated:", len(samples))
    print("Exact matches in training:", exact_matches)
    print("Duplicates among generated samples:", duplicates)
    print("Test dataset loaded: NO")
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
