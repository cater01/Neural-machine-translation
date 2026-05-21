from pathlib import Path
import re

import matplotlib.pyplot as plt


def read_bleu(path):
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    match = re.search(r"BLEU=([0-9.]+)", text)
    if match:
        return float(match.group(1))
    raise ValueError(f"找不到 BLEU: {path}")


def plot_decoding_bleu():
    results = [
        (
            "Greedy",
            "results/translations/multi30k_attention_greedy.txt",
        ),
        (
            "Beam Search\nbeam=3",
            "results/translations/multi30k_attention_beam3.txt",
        ),
    ]

    labels = []
    bleu_scores = []

    for label, path in results:
        labels.append(label)
        bleu_scores.append(read_bleu(path))

    output_path = Path("results/figures/multi30k_decoding_bleu.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 5))
    bars = plt.bar(labels, bleu_scores)

    for bar, score in zip(bars, bleu_scores):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{score:.2f}",
            ha="center",
            va="bottom",
        )

    plt.ylabel("BLEU")
    plt.title("Effect of Decoding Strategy on Multi30K")
    plt.ylim(0, max(bleu_scores) + 5)
    plt.tight_layout()

    plt.savefig(output_path, dpi=200)
    plt.close()

    print("已保存:", output_path)


def main():
    plot_decoding_bleu()


if __name__ == "__main__":
    main()