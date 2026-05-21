import argparse
import sys
from pathlib import Path

import torch
import sacrebleu

from src.dataset import read_tsv_parallel
from src.decode import load_model, greedy_decode, beam_search_decode


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


def evaluate_model(
    checkpoint_path,
    test_path,
    method="greedy",
    beam_size=3,
    max_len=30,
    output_path=None,
):
    """
    在测试集上评估模型，计算 BLEU，并保存翻译结果。

    test_path:
    每行格式：
    src_sentence<TAB>trg_sentence
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, src_vocab, trg_vocab, model_type = load_model(
        checkpoint_path=checkpoint_path,
        device=device,
    )

    test_pairs = read_tsv_parallel(test_path)

    hypotheses = []
    references = []

    output_lines = []

    for idx, (src_sentence, trg_sentence) in enumerate(test_pairs, start=1):
        if method == "greedy":
            output_tokens, attention_history = greedy_decode(
                model=model,
                model_type=model_type,
                sentence=src_sentence,
                src_vocab=src_vocab,
                trg_vocab=trg_vocab,
                device=device,
                max_len=max_len,
            )
            score_text = ""

        elif method == "beam":
            output_tokens, attention_history, beam_score = beam_search_decode(
                model=model,
                model_type=model_type,
                sentence=src_sentence,
                src_vocab=src_vocab,
                trg_vocab=trg_vocab,
                device=device,
                beam_size=beam_size,
                max_len=max_len,
            )
            score_text = f"\tbeam_score={beam_score:.4f}"

        else:
            raise ValueError(f"Unknown method: {method}")

        hypothesis = " ".join(output_tokens)
        reference = trg_sentence

        hypotheses.append(hypothesis)
        references.append(reference)

        output_lines.append(
            f"{idx}\tSRC: {src_sentence}\tREF: {reference}\tHYP: {hypothesis}{score_text}"
        )

    # sacrebleu 的 references 需要是 List[List[str]]
    bleu = sacrebleu.corpus_bleu(hypotheses, [references])

    print("模型类型:", model_type)
    print("解码方法:", method)
    if method == "beam":
        print("beam_size:", beam_size)
    print("测试集样本数:", len(test_pairs))
    print(f"BLEU: {bleu.score:.2f}")

    print("\n翻译样例:")
    for line in output_lines[:10]:
        print(line)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as f:
            f.write(f"model_type={model_type}\n")
            f.write(f"method={method}\n")
            if method == "beam":
                f.write(f"beam_size={beam_size}\n")
            f.write(f"BLEU={bleu.score:.4f}\n")
            f.write("\n")
            for line in output_lines:
                f.write(line + "\n")

        print("\n翻译结果已保存到:", output_path)

    return bleu.score


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="results/checkpoints/best_attention_multi30k.pt",
        help="模型 checkpoint 路径",
    )

    parser.add_argument(
        "--test_path",
        type=str,
        default="data/multi30k/test.tsv",
        help="测试集路径",
    )

    parser.add_argument(
        "--method",
        type=str,
        default="greedy",
        choices=["greedy", "beam"],
        help="解码方法",
    )

    parser.add_argument(
        "--beam_size",
        type=int,
        default=3,
        help="Beam Search 的 beam size",
    )

    parser.add_argument(
        "--max_len",
        type=int,
        default=30,
        help="最大生成长度",
    )

    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="保存翻译结果的路径",
    )

    args = parser.parse_args()

    evaluate_model(
        checkpoint_path=args.checkpoint,
        test_path=args.test_path,
        method=args.method,
        beam_size=args.beam_size,
        max_len=args.max_len,
        output_path=args.output_path,
    )


if __name__ == "__main__":
    main()
