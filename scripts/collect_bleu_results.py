from pathlib import Path
import re
import pandas as pd


FILES = [
    ("Baseline", "Seq2Seq without Attention", "Greedy", "multi30k_baseline_greedy.txt"),
    ("Attention", "Seq2Seq with Attention", "Greedy", "multi30k_attention_greedy.txt"),
    ("Attention + Beam", "Seq2Seq with Attention", "Beam Search, beam=3", "multi30k_attention_beam3.txt"),
    ("H128-D0.2", "Attention", "Greedy", "multi30k_attention_h128_d02_greedy.txt"),
    ("H256-D0.2", "Attention", "Greedy", "multi30k_attention_greedy.txt"),
    ("H256-D0.1", "Attention", "Greedy", "multi30k_attention_h256_d01_greedy.txt"),
    ("H256-D0.3", "Attention", "Greedy", "multi30k_attention_h256_d03_greedy.txt"),
]


def read_bleu(path):
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    match = re.search(r"BLEU=([0-9.]+)", text)
    if match:
        return float(match.group(1))
    return None


def dataframe_to_markdown(df):
    columns = list(df.columns)
    rows = []

    rows.append("| " + " | ".join(columns) + " |")
    rows.append("| " + " | ".join(["---"] * len(columns)) + " |")

    for _, row in df.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if pd.isna(value):
                values.append("")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")

    return "\n".join(rows)


def main():
    rows = []

    for exp, model, decoding, filename in FILES:
        path = Path("results/translations") / filename

        if not path.exists():
            bleu = None
        else:
            bleu = read_bleu(path)

        rows.append({
            "实验": exp,
            "数据集": "Multi30K En-De 子集",
            "训练规模": "train=3000, valid=500",
            "模型": model,
            "解码方式": decoding,
            "BLEU": bleu,
        })

    df = pd.DataFrame(rows)

    out_csv = Path("results/multi30k_results_summary.csv")
    out_md = Path("results/multi30k_results_summary.md")

    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    out_md.write_text(dataframe_to_markdown(df), encoding="utf-8")

    print(df)
    print("已保存:", out_csv)
    print("已保存:", out_md)


if __name__ == "__main__":
    main()
