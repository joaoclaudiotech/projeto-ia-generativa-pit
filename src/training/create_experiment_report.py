import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(".")
METRICS = ROOT / "reports" / "metrics"
FIGURES = ROOT / "reports" / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


bigram = read_json(METRICS / "bigram_training.json")
transformer = read_json(METRICS / "transformer_training.json")
lr_v1 = read_json(METRICS / "experiments" / "lr_comparison.json")
lr_v2 = read_json(METRICS / "experiments_v2" / "lr_comparison_v2.json")
architecture = read_json(
    METRICS / "experiments_comparison" / "comparison_summary.json"
)

# Resultados principais para comparação.
results = [
    {
        "name": "Bigram",
        "loss": bigram["best_validation_macro_loss"],
        "epoch": bigram["best_epoch"],
        "parameters": bigram["parameters"],
        "group": "Baseline",
    },
    {
        "name": "Transformer original",
        "loss": transformer["training"]["best_validation_macro_loss"],
        "epoch": transformer["training"]["best_epoch"],
        "parameters": transformer["parameters"],
        "group": "Baseline",
    },
]

# Experimentos v2: mesmo protocolo de inicialização e ordem dos batches.
for item in lr_v2["ranking"]:
    results.append({
        "name": item["experiment"],
        "loss": item["best_validation_macro_loss"],
        "epoch": item["best_epoch"],
        "parameters": 28836,
        "group": "Learning rate v2",
    })

# Experimentos de arquitetura.
for item in architecture["results"]:
    results.append({
        "name": item["experiment"],
        "loss": item["best_validation_macro_loss"],
        "epoch": item["best_epoch"],
        "parameters": item["architecture"]["parameters"],
        "group": "Arquitetura",
    })

results.sort(key=lambda item: item["loss"])

# Gráfico comparativo.
labels = [item["name"] for item in results]
values = [item["loss"] for item in results]

fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.bar(labels, values)

ax.set_title("Comparação dos experimentos — loss macro de validação")
ax.set_ylabel("Validation macro loss (menor é melhor)")
ax.set_xlabel("Experimento")
ax.tick_params(axis="x", labelrotation=25)
ax.grid(axis="y", alpha=0.25)

for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.008,
        f"{value:.4f}",
        ha="center",
        va="bottom",
        fontsize=8,
    )

fig.tight_layout()
chart_path = FIGURES / "all_experiments_validation_comparison.png"
fig.savefig(chart_path, dpi=180, bbox_inches="tight")
plt.close(fig)

# Relatório Markdown.
lines = [
    "# Relatório consolidado dos experimentos",
    "",
    "## 1. Objetivo",
    "",
    "Comparar o baseline Bigram, o Transformer causal condicionado, "
    "diferentes taxas de aprendizado e alterações de arquitetura.",
    "",
    "A seleção dos modelos foi realizada com base na loss macro de validação. "
    "Os resultados de validação não devem ser interpretados como métricas do conjunto de teste.",
    "",
    "## 2. Comparação principal",
    "",
    "| Experimento | Loss macro de validação | Melhor época | Parâmetros |",
    "|---|---:|---:|---:|",
]

for item in results:
    lines.append(
        f"| {item['name']} | {item['loss']:.6f} | "
        f"{item['epoch']} | {item['parameters']:,} |"
    )

lines += [
    "",
    "![Comparação dos experimentos](figures/all_experiments_validation_comparison.png)",
    "",
    "## 3. Baselines e avaliação de teste já registrada",
    "",
    "| Modelo | Loss macro de validação | Loss macro de teste |",
    "|---|---:|---:|",
    f"| Bigram | {bigram['best_validation_macro_loss']:.6f} | "
    f"{bigram['test_metrics']['macro_loss']:.6f} |",
    f"| Transformer original | "
    f"{transformer['training']['best_validation_macro_loss']:.6f} | "
    f"{transformer['test_metrics']['macro_loss']:.6f} |",
    "",
    "Os valores de teste acima são resultados já registrados nos arquivos originais. "
    "Não houve nova avaliação do conjunto de teste nesta consolidação.",
    "",
    "## 4. Comparação de learning rates — protocolo v2",
    "",
    "O protocolo v2 utilizou a mesma inicialização dos pesos e a mesma ordem "
    "de batches de treinamento para as três taxas de aprendizado.",
    "",
    "| Learning rate | Loss macro de validação | Melhor época |",
    "|---:|---:|---:|",
]

for item in lr_v2["ranking"]:
    lines.append(
        f"| {item['learning_rate']} | "
        f"{item['best_validation_macro_loss']:.6f} | "
        f"{item['best_epoch']} |"
    )

lines += [
    "",
    f"Melhor taxa no protocolo v2: **{lr_v2['ranking'][0]['learning_rate']}**, "
    f"com loss macro de validação de "
    f"**{lr_v2['ranking'][0]['best_validation_macro_loss']:.6f}**.",
    "",
    "### Experimentos v1",
    "",
    "A primeira comparação de learning rates foi realizada com outro protocolo "
    "e seis épocas. Seus resultados são históricos e não devem ser misturados "
    "diretamente ao ranking v2.",
    "",
    "| Experimento | Learning rate | Loss macro de validação | Melhor época |",
    "|---|---:|---:|---:|",
]

for key, item in lr_v1["experiments_detail"].items():
    lines.append(
        f"| {key} | {item['learning_rate']} | "
        f"{item['best_validation_macro_loss']:.6f} | "
        f"{item['best_epoch']} |"
    )

lines += [
    "",
    "## 5. Comparação de arquitetura e condicionamento",
    "",
    "| Experimento | Parâmetros | Loss macro de validação | Melhor época |",
    "|---|---:|---:|---:|",
]

for item in architecture["results"]:
    lines.append(
        f"| {item['experiment']} | "
        f"{item['architecture']['parameters']:,} | "
        f"{item['best_validation_macro_loss']:.6f} | "
        f"{item['best_epoch']} |"
    )

lines += [
    "",
    "### Interpretação",
    "",
    "O Transformer maior obteve a menor loss macro de validação entre os "
    "experimentos registrados. Entretanto, seu melhor resultado ocorreu "
    "na última época configurada (12), portanto a convergência não está demonstrada.",
    "",
    "A ablação sem condicionamento apresentou resultado inferior ao Transformer "
    "condicionado v2. Isso é compatível com a contribuição do sinal de categoria, "
    "mas a comparação não deve ser tratada como prova causal isolada: os hashes "
    "de inicialização registrados são diferentes.",
    "",
    "## 6. Protocolo e integridade",
    "",
    f"- Seed dos experimentos v2: {lr_v2['controlled_hyperparameters']['seed']}.",
    f"- Otimizador dos experimentos de arquitetura: {architecture['protocol']['optimizer']}.",
    "- Os experimentos v2 não carregaram o conjunto de teste.",
    "- Os experimentos de arquitetura não carregaram o conjunto de teste.",
    "- A seleção dos checkpoints foi baseada na validação.",
    "- Os experimentos foram executados em CPU.",
    "",
    "## 7. Limitações",
    "",
    "- Os experimentos utilizam uma única seed; não há análise de variabilidade entre seeds.",
    "- O Transformer maior atingiu seu melhor resultado na última época.",
    "- A ablação não possui inicialização idêntica à do experimento condicionado.",
    "- Menor loss não garante, isoladamente, nomes mais naturais ou controle semântico perfeito.",
    "- A avaliação qualitativa identificou limitações no controle das categorias.",
    "",
    "## 8. Próxima decisão experimental",
    "",
    "O Transformer maior é o principal candidato pelo resultado de validação, "
    "mas ainda precisa ser verificado quanto à compatibilidade com a inferência "
    "e à estabilidade do treinamento. O checkpoint atualmente utilizado pela API "
    "não deve ser considerado automaticamente substituído por este resultado.",
    "",
    "A avaliação final no conjunto de teste deve ocorrer somente depois da "
    "escolha documentada do checkpoint definitivo.",
    "",
]

report_path = ROOT / "reports" / "experiment_comparison.md"
report_path.write_text("\n".join(lines), encoding="utf-8")

print("Relatório criado:", report_path)
print("Gráfico criado:", chart_path)
print("\nRanking por loss macro de validação:")

for position, item in enumerate(results, start=1):
    print(
        f"{position}. {item['name']}: "
        f"{item['loss']:.6f} "
        f"(época {item['epoch']}, {item['parameters']:,} parâmetros)"
    )
