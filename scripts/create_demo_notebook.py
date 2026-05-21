import nbformat as nbf
from pathlib import Path


def main():
    nb = nbf.v4.new_notebook()

    cells = []

    cells.append(nbf.v4.new_markdown_cell(
        "# 神经网络机器翻译模型实验展示\n\n"
        "本 Notebook 用于展示 Seq2Seq、Attention、Beam Search 在 Multi30K English-German 子集上的实验过程和结果。"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 1. 查看 Multi30K 数据样例"))

    cells.append(nbf.v4.new_code_cell(
        "from pathlib import Path\n\n"
        "train_path = Path('../data/multi30k/train.tsv')\n"
        "lines = train_path.read_text(encoding='utf-8').splitlines()\n"
        "for line in lines[:5]:\n"
        "    print(line)\n"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 2. 查看实验结果表"))

    cells.append(nbf.v4.new_code_cell(
        "import pandas as pd\n\n"
        "df = pd.read_csv('../results/multi30k_results_summary.csv')\n"
        "df\n"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 3. Loss 曲线"))

    cells.append(nbf.v4.new_code_cell(
        "from IPython.display import Image, display\n\n"
        "display(Image(filename='../results/figures/multi30k_loss_curve.png'))\n"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 4. Attention 热力图"))

    cells.append(nbf.v4.new_code_cell(
        "display(Image(filename='../results/figures/multi30k_attention_heatmap.png'))\n"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 5. 翻译样例：Baseline"))

    cells.append(nbf.v4.new_code_cell(
        "from pathlib import Path\n\n"
        "path = Path('../results/translations/multi30k_baseline_greedy.txt')\n"
        "print('\\n'.join(path.read_text(encoding='utf-8', errors='ignore').splitlines()[:15]))\n"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 6. 翻译样例：Attention + Greedy"))

    cells.append(nbf.v4.new_code_cell(
        "path = Path('../results/translations/multi30k_attention_greedy.txt')\n"
        "print('\\n'.join(path.read_text(encoding='utf-8', errors='ignore').splitlines()[:15]))\n"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 7. 翻译样例：Attention + Beam Search"))

    cells.append(nbf.v4.new_code_cell(
        "path = Path('../results/translations/multi30k_attention_beam3.txt')\n"
        "print('\\n'.join(path.read_text(encoding='utf-8', errors='ignore').splitlines()[:15]))\n"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 8. 简要分析\n\n"
        "- Baseline BLEU 较低，说明普通 Seq2Seq 只依赖 Encoder 最后 hidden state 时信息压缩能力有限。\n"
        "- Attention 明显提升 BLEU，说明 Decoder 动态关注源句子不同位置有助于翻译。\n"
        "- Beam Search 相比 Greedy 有小幅提升，说明保留多个候选路径可以改善局部最优问题。\n"
        "- 本实验基于 Multi30K 子集，结果主要用于比较不同方法的相对效果。"
    ))

    nb["cells"] = cells

    out_path = Path("notebooks/demo.ipynb")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print("已生成:", out_path)


if __name__ == "__main__":
    main()