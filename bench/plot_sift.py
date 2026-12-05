"""Plot the SIFT1M recall trade-offs from the two benchmark CSVs."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


RESULTS = Path(__file__).resolve().parent / "results"


def read_rows(filename):
    with (RESULTS / filename).open(newline="", encoding="utf-8") as source:
        return sorted((row for row in csv.DictReader(source) if row["method"] == "HNSW"),
                      key=lambda row: int(row["ef_search"]))


def plot(datasets, column, title, xlabel, filename):
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for label, rows, marker in datasets:
        x = [float(row[column]) for row in rows]
        recall = [float(row["recall_at_10"]) for row in rows]
        ax.plot(x, recall, marker=marker, linewidth=2, label=label)
    ax.set(title=title, xlabel=xlabel, ylabel="Recall@10", xscale="log")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.savefig(RESULTS / filename, dpi=160)
    plt.close(fig)


def main():
    datasets = [("100,000 base vectors", read_rows("sift_100k.csv"), "o"),
                ("1,000,000 base vectors", read_rows("sift_1m.csv"), "s")]
    plot(datasets, "avg_us_per_query", "SIFT1M: HNSW recall vs. search latency",
         "Mean search time (µs/query, log scale)", "sift_recall_vs_us.png")
    plot(datasets, "avg_evaluations_per_query", "SIFT1M: HNSW recall vs. distance evaluations",
         "Mean distance evaluations per query (log scale)", "sift_recall_vs_evaluations.png")


if __name__ == "__main__":
    main()
