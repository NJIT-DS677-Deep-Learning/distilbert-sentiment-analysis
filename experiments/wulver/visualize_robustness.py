"""Generate five figures from validated Wulver statistical summaries.

No inference or training. Requires matplotlib.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "wulver"
FIGURES = RESULTS / "figures"

MODELS = ("published", "independent", "tfidf")
LABELS = {
    "published": "Published DistilBERT",
    "independent": "Independent DistilBERT",
    "tfidf": "TF-IDF + LR",
}
COLORS = {
    "published": "#0072B2",
    "independent": "#E69F00",
    "tfidf": "#009E73",
}

with (RESULTS / "overall_statistical_summary.json").open() as f:
    overall = json.load(f)

with (RESULTS / "besstie_subgroup_statistical_summary.json").open() as f:
    subgroup = json.load(f)

assert overall["confidence_level"] == 0.95
assert subgroup["confidence_level"] == 0.95
assert subgroup["n"] == 1211

FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 250,
})


def save(fig, filename):
    path = FIGURES / filename
    fig.savefig(path, dpi=250, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print(f"Saved: {path}")


def interval_error(stats):
    """Return lower/upper asymmetric Wilson errors in percentage points."""
    value = 100 * stats["accuracy"]
    lower = 100 * stats["wilson_95_lower"]
    upper = 100 * stats["wilson_95_upper"]
    return value - lower, upper - value


# ----------------------------------------------------------
# Figure 1 — Overall accuracy with Wilson intervals
# ----------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 5.5))
positions = list(range(len(MODELS)))
width = 0.36

for dataset_index, (dataset, dataset_label, color) in enumerate((
    ("sst2", "SST-2", "#4477AA"),
    ("besstie", "BESSTIE", "#EE8844"),
)):
    xs = [x + (dataset_index - 0.5) * width
          for x in positions]
    stats = [
        overall["datasets"][dataset]["models"][m]
        for m in MODELS
    ]
    values = [100 * s["accuracy"] for s in stats]
    errors = [interval_error(s) for s in stats]

    ax.bar(xs, values, width * 0.92, label=dataset_label,
           color=color, alpha=0.92)
    ax.errorbar(
        xs, values,
        yerr=[
            [e[0] for e in errors],
            [e[1] for e in errors],
        ],
        fmt="none", ecolor="#222222",
        capsize=4, linewidth=1.3,
    )

    for x, value, error in zip(xs, values, errors):
        ax.text(x, value + error[1] + 1.3,
                f"{value:.1f}%",
                ha="center", fontsize=9)

ax.set_xticks(positions)
ax.set_xticklabels([LABELS[m] for m in MODELS])
ax.set_ylim(0, 100)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Sentiment classification accuracy across datasets")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)
save(fig, "01_overall_accuracy.png")


# ----------------------------------------------------------
# Figure 2 — Observed accuracy degradation
# ----------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 5))

drops = [
    100 * (
        overall["datasets"]["sst2"]["models"][m]["accuracy"]
        - overall["datasets"]["besstie"]["models"][m]["accuracy"]
    )
    for m in MODELS
]

ax.bar(range(3), drops,
       color=[COLORS[m] for m in MODELS], width=0.57)

for i, value in enumerate(drops):
    ax.text(i, value + 0.2, f"{value:.2f} pp",
            ha="center", fontweight="bold")

ax.set_xticks(range(3))
ax.set_xticklabels([LABELS[m] for m in MODELS])
ax.set_ylabel("Accuracy decrease (percentage points)")
ax.set_ylim(0, max(drops) + 2)
ax.set_title("Observed accuracy decrease: SST-2 to BESSTIE")
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)
fig.text(
    0.5, 0.01,
    "Descriptive comparison of two different validation datasets.",
    ha="center", fontsize=9, color="#555555"
)
save(fig, "02_accuracy_degradation.png")


# ----------------------------------------------------------
# Figures 3 and 4 — Subgroup accuracy with Wilson intervals
# ----------------------------------------------------------
def subgroup_dotplot(field, categories, display_labels,
                     title, filename):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    offsets = (-0.22, 0.0, 0.22)
    centers = list(range(len(categories)))

    for offset, model in zip(offsets, MODELS):
        stats = [
            subgroup["groups"][field][category]["models"][model]
            for category in categories
        ]
        values = [100 * s["accuracy"] for s in stats]
        errors = [interval_error(s) for s in stats]
        ys = [center + offset for center in centers]

        ax.errorbar(
            values, ys,
            xerr=[
                [e[0] for e in errors],
                [e[1] for e in errors],
            ],
            fmt="o", markersize=6,
            linewidth=1.6, capsize=3,
            color=COLORS[model],
            label=LABELS[model],
        )

    ax.set_yticks(centers)
    ax.set_yticklabels(display_labels)
    ax.invert_yaxis()
    ax.set_xlim(60, 95)
    ax.set_xlabel("Accuracy (%) with Wilson 95% confidence interval")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    fig.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    fig.subplots_adjust(bottom=0.26)
    save(fig, filename)


varieties = ("en-AU", "en-IN", "en-UK")
subgroup_dotplot(
    "variety",
    varieties,
    [
        f"{name} (n={subgroup['groups']['variety'][key]['n']})"
        for key, name in zip(
            varieties,
            ("Australian English", "Indian English",
             "British English"),
        )
    ],
    "BESSTIE accuracy by English variety",
    "03_english_variety_accuracy.png",
)

sources = ("google", "reddit")
subgroup_dotplot(
    "source",
    sources,
    [
        f"{name} (n={subgroup['groups']['source'][key]['n']})"
        for key, name in zip(
            sources, ("Google reviews", "Reddit comments")
        )
    ],
    "BESSTIE accuracy by data source",
    "04_source_accuracy.png",
)


# ----------------------------------------------------------
# Figure 5 — Sarcasm, F1, recall, and class imbalance
# ----------------------------------------------------------
sarcastic = subgroup["groups"]["sarcasm"]["1"]

assert sarcastic["n"] == 175
assert sarcastic["negative_support"] == 171
assert sarcastic["positive_support"] == 4

stats = [sarcastic["models"][m] for m in MODELS]
xs = list(range(3))
colors = [COLORS[m] for m in MODELS]

fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))

# Accuracy with Wilson intervals
accuracies = [100 * s["accuracy"] for s in stats]
accuracy_errors = [interval_error(s) for s in stats]

axes[0].bar(xs, accuracies, color=colors, width=0.65)
axes[0].errorbar(
    xs, accuracies,
    yerr=[
        [e[0] for e in accuracy_errors],
        [e[1] for e in accuracy_errors],
    ],
    fmt="none", ecolor="black", capsize=4,
)
baseline = 100 * 171 / 175
axes[0].axhline(
    baseline, color="#B22222", linestyle="--",
    linewidth=1.5,
)
axes[0].set_title("Overall accuracy")
axes[0].set_ylabel("Accuracy (%)")
axes[0].text(
    0.98, 0.90,
    f"Always-negative: {baseline:.1f}%",
    transform=axes[0].transAxes,
    ha="right",
    va="top",
    fontsize=8,
    color="#B22222",
)

# Macro F1
f1s = [100 * s["macro_f1"] for s in stats]
axes[1].bar(xs, f1s, color=colors, width=0.65)
axes[1].set_title("Macro F1")
axes[1].set_ylabel("Macro F1 (%)")

# Positive-class recall with Wilson intervals
recalls = [
    s["class_recall"]["positive"] for s in stats
]
recall_values = [100 * r["recall"] for r in recalls]
recall_errors = [
    (
        100 * (r["recall"] - r["wilson_95_lower"]),
        100 * (r["wilson_95_upper"] - r["recall"]),
    )
    for r in recalls
]

axes[2].bar(xs, recall_values, color=colors, width=0.65)
axes[2].errorbar(
    xs, recall_values,
    yerr=[
        [e[0] for e in recall_errors],
        [e[1] for e in recall_errors],
    ],
    fmt="none", ecolor="black", capsize=4,
)
axes[2].set_title("Positive-class recall")
axes[2].set_ylabel("Recall (%)")

for ax in axes:
    ax.set_xticks(xs)
    ax.set_xticklabels(
        ["Published", "Independent", "TF-IDF"],
        rotation=18,
    )
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

for i, r in enumerate(recalls):
    axes[2].text(
        i, 4,
        f"{r['correct']}/{r['support']}",
        ha="center", fontsize=9,
    )

fig.suptitle(
    "BESSTIE sarcastic examples: severe class imbalance",
    fontsize=15, fontweight="bold",
)
fig.text(
    0.5, 0.005,
    "n=175: 171 negative and only 4 positive examples. "
    "Positive recall intervals are highly uncertain.",
    ha="center", fontsize=10, color="#555555",
)
fig.tight_layout(rect=(0, 0.055, 1, 0.94))
save(fig, "05_sarcasm_class_imbalance.png")

print("\nALL FIVE FIGURES GENERATED SUCCESSFULLY.")
