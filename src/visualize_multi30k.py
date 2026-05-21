import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from src.decode import load_model, greedy_decode


def load_log(path):
    path = Path(path)
    if not path.exists():
        print("找不到日志:", path)
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def plot_multi30k_loss():
    logs = [
        ("Baseline", "results/train_multi30k_log.json"),
        ("Attention H256-D0.2", "results/train_attention_multi30k_log.json"),
        ("Attention H128-D0.2", "results/train_attention_multi30k_h128_d02_full_log.json"),
        ("Attention H256-D0.1", "results/train_attention_multi30k_h256_d01_full_log.json"),
        ("Attention H256-D0.3", "results/train_attention_multi30k_h256_d03_full_log.json"),
    ]

    output_path = Path("results/figures/multi30k_loss_curve.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))

    for label, path in logs:
        log = load_log(path)
        if log is None:
            continue

        valid_loss = log["valid_loss"]
        epochs = list(range(1, len(valid_loss) + 1))

        plt.plot(epochs, valid_loss, label=f"{label} Valid Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Validation Loss")
    plt.title("Multi30K Validation Loss Curves")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(output_path, dpi=200)
    plt.close()

    print("已保存:", output_path)


def plot_multi30k_attention_heatmap():
    checkpoint_path = "results/checkpoints/best_attention_multi30k.pt"
    sentence = "a girl in karate uniform breaking a stick with a front kick ."

    output_path = Path("results/figures/multi30k_attention_heatmap.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, src_vocab, trg_vocab, model_type = load_model(checkpoint_path, device)

    output_tokens, attention_history = greedy_decode(
        model=model,
        model_type=model_type,
        sentence=sentence,
        src_vocab=src_vocab,
        trg_vocab=trg_vocab,
        device=device,
        max_len=30,
    )

    src_tokens = src_vocab.tokenize(sentence)

    if len(attention_history) == len(output_tokens) + 1:
        y_tokens = output_tokens + ["<eos>"]
    else:
        y_tokens = output_tokens

    attention_matrix = attention_history[:len(y_tokens)]

    plt.figure(figsize=(10, 6))
    plt.imshow(attention_matrix, aspect="auto")

    plt.xticks(range(len(src_tokens)), src_tokens, rotation=45, ha="right")
    plt.yticks(range(len(y_tokens)), y_tokens)

    plt.xlabel("Source Tokens")
    plt.ylabel("Generated Target Tokens")
    plt.title("Multi30K Attention Heatmap")
    plt.colorbar(label="Attention Weight")
    plt.tight_layout()

    plt.savefig(output_path, dpi=200)
    plt.close()

    print("输入:", sentence)
    print("翻译:", " ".join(output_tokens))
    print("已保存:", output_path)


def main():
    plot_multi30k_loss()
    plot_multi30k_attention_heatmap()


if __name__ == "__main__":
    main()