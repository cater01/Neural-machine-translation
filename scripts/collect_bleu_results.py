from pathlib import Path
import re
import pandas as pd


FILES = [
    # 主实验：模型结构和解码方式对比
    {
        "实验类别": "主实验",
        "实验": "Baseline",
        "模型": "Seq2Seq without Attention",
        "hidden_dim": 256,
        "dropout": 0.2,
        "解码方式": "Greedy",
        "文件名": "multi30k_baseline_greedy.txt",
    },
    {
        "实验类别": "主实验",
        "实验": "Attention",
        "模型": "Seq2Seq with Attention",
        "hidden_dim": 256,
        "dropout": 0.2,
        "解码方式": "Greedy",
        "文件名": "multi30k_attention_greedy.txt",
    },
    {
        "实验类别": "主实验",
        "实验": "Attention + Beam",
        "模型": "Seq2Seq with Attention",
        "hidden_dim": 256,
        "dropout": 0.2,
        "解码方式": "Beam Search, beam=3",
        "文件名": "multi30k_attention_beam3.txt",
    },

    # 参数实验：hidden size 对比
    {
        "实验类别": "参数实验",
        "实验": "H128-D0.2",
        "模型": "Seq2Seq with Attention",
        "hidden_dim": 128,
        "dropout": 0.2,
        "解码方式": "Greedy",
        "文件名": "multi30k_attention_h128_d02_full_greedy.txt",
    },
    {
        "实验类别": "参数实验",
        "实验": "H256-D0.2",
        "模型": "Seq2Seq with Attention",
        "hidden_dim": 256,
        "dropout": 0.2,
        "解码方式": "Greedy",
        "文件名": "multi30k_attention_greedy.txt",
    },

    # 参数实验：dropout 对比
    {
        "实验类别": "参数实验",
        "实验": "H256-D0.1",
        "模型": "Seq2Seq with Attention",
        "hidden_dim": 256,
        "dropout": 0.1,
        "解码方式": "Greedy",
        "文件名": "multi30k_attention_h256_d01_full_greedy.txt",
    },
    {
        "实验类别": "参数实验",
        "实验": "H256-D0.3",
        "模型": "Seq2Seq with Attention",
        "hidden_dim": 256,
        "dropout": 0.3,
        "解码方式": "Greedy",
        "文件名": "multi30k_attention_h256_d03_full_greedy.txt",
    },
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

    for item in FILES:
        path = Path("results/translations") / item["文件名"]

        if not path.exists():
            bleu = None
            status = "missing"
        else:
            bleu = read_bleu(path)
            status = "ok"

        rows.append({
            "实验类别": item["实验类别"],
            "实验": item["实验"],
            "数据集": "Multi30K En-De",
            "训练规模": "train=full, valid=full",
            "模型": item["模型"],
            "hidden_dim": item["hidden_dim"],
            "dropout": item["dropout"],
            "解码方式": item["解码方式"],
            "BLEU": bleu,
            "结果文件": item["文件名"],
            "状态": status,
        })

    df = pd.DataFrame(rows)

    out_csv = Path("results/multi30k_results_summary.csv")
    out_md = Path("results/multi30k_results_summary.md")

    out_csv.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    out_md.write_text(dataframe_to_markdown(df), encoding="utf-8")

    print(df)
    print("已保存:", out_csv)
    print("已保存:", out_md)

    missing = df[df["状态"] == "missing"]
    if len(missing) > 0:
        print("\n以下结果文件还不存在，需要先训练/评估对应模型：")
        for filename in missing["结果文件"].tolist():
            print("-", filename)


if __name__ == "__main__":
    main()