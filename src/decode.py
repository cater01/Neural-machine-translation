import argparse
from pathlib import Path

import torch

from src.vocab import Vocab
from src.model import (
    Encoder,
    Decoder,
    Seq2Seq,
    AttentionDecoder,
    AttentionSeq2Seq,
)
from src.attention import BahdanauAttention


def load_model(checkpoint_path, device):
    """
    自动加载 baseline Seq2Seq 或 Attention Seq2Seq。
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model_type = checkpoint.get("model_type", "baseline")

    src_vocab = Vocab.load(checkpoint["src_vocab_path"])
    trg_vocab = Vocab.load(checkpoint["trg_vocab_path"])

    encoder = Encoder(
        input_dim=checkpoint["input_dim"],
        embedding_dim=checkpoint["embedding_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        dropout=checkpoint["dropout"],
    )

    if model_type == "attention":
        attention = BahdanauAttention(
            hidden_dim=checkpoint["hidden_dim"]
        )

        decoder = AttentionDecoder(
            output_dim=checkpoint["output_dim"],
            embedding_dim=checkpoint["embedding_dim"],
            hidden_dim=checkpoint["hidden_dim"],
            attention=attention,
            dropout=checkpoint["dropout"],
        )

        model = AttentionSeq2Seq(
            encoder=encoder,
            decoder=decoder,
            device=device,
        ).to(device)

    else:
        decoder = Decoder(
            output_dim=checkpoint["output_dim"],
            embedding_dim=checkpoint["embedding_dim"],
            hidden_dim=checkpoint["hidden_dim"],
            dropout=checkpoint["dropout"],
        )

        model = Seq2Seq(
            encoder=encoder,
            decoder=decoder,
            device=device,
        ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, src_vocab, trg_vocab, model_type


def greedy_decode(model, model_type, sentence, src_vocab, trg_vocab, device, max_len=30):
    """
    Greedy Decoding：
    每一步选择概率最高的 token。

    baseline 模型和 attention 模型共用这个函数。
    """
    model.eval()

    src_ids = src_vocab.encode(sentence)
    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)

    sos_id = trg_vocab.token_to_id[trg_vocab.sos_token]
    eos_id = trg_vocab.token_to_id[trg_vocab.eos_token]

    generated_ids = []
    attention_history = []

    with torch.no_grad():
        encoder_outputs, hidden = model.encoder(src_tensor)

        input_token = torch.tensor([sos_id], dtype=torch.long, device=device)

        for _ in range(max_len):
            if model_type == "attention":
                prediction, hidden, attention_weights = model.decoder(
                    input_token,
                    hidden,
                    encoder_outputs,
                )
                attention_history.append(attention_weights.squeeze(0).cpu().tolist())
            else:
                prediction, hidden = model.decoder(
                    input_token,
                    hidden,
                )

            next_token = prediction.argmax(dim=1)
            next_token_id = next_token.item()

            if next_token_id == eos_id:
                break

            generated_ids.append(next_token_id)

            input_token = next_token

    tokens = trg_vocab.decode(generated_ids, remove_special=True)

    return tokens, attention_history

def beam_search_decode(
    model,
    model_type,
    sentence,
    src_vocab,
    trg_vocab,
    device,
    beam_size=3,
    max_len=30,
):
    """
    Beam Search Decoding。

    每一步保留 beam_size 条候选路径。
    当前版本主要支持单句翻译。
    """
    model.eval()

    src_ids = src_vocab.encode(sentence)
    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)

    sos_id = trg_vocab.token_to_id[trg_vocab.sos_token]
    eos_id = trg_vocab.token_to_id[trg_vocab.eos_token]

    with torch.no_grad():
        encoder_outputs, hidden = model.encoder(src_tensor)

        # 每个 beam 保存：
        # tokens: 当前生成的 token id 序列
        # score: 累积 log 概率
        # hidden: 当前 hidden state
        # attentions: attention 权重历史
        beams = [
            {
                "tokens": [sos_id],
                "score": 0.0,
                "hidden": hidden,
                "attentions": [],
            }
        ]

        completed = []

        for _ in range(max_len):
            new_beams = []

            for beam in beams:
                last_token_id = beam["tokens"][-1]

                # 如果已经生成 <eos>，放入 completed
                if last_token_id == eos_id:
                    completed.append(beam)
                    continue

                input_token = torch.tensor(
                    [last_token_id],
                    dtype=torch.long,
                    device=device,
                )

                if model_type == "attention":
                    prediction, new_hidden, attention_weights = model.decoder(
                        input_token,
                        beam["hidden"],
                        encoder_outputs,
                    )

                    new_attention = attention_weights.squeeze(0).cpu().tolist()

                else:
                    prediction, new_hidden = model.decoder(
                        input_token,
                        beam["hidden"],
                    )

                    new_attention = None

                log_probs = torch.log_softmax(prediction, dim=1)
                top_log_probs, top_ids = log_probs.topk(beam_size, dim=1)

                for log_prob, token_id in zip(top_log_probs[0], top_ids[0]):
                    token_id = token_id.item()
                    log_prob = log_prob.item()

                    new_tokens = beam["tokens"] + [token_id]
                    new_score = beam["score"] + log_prob

                    if new_attention is not None:
                        new_attentions = beam["attentions"] + [new_attention]
                    else:
                        new_attentions = beam["attentions"]

                    new_beams.append(
                        {
                            "tokens": new_tokens,
                            "score": new_score,
                            "hidden": new_hidden,
                            "attentions": new_attentions,
                        }
                    )

            # 如果所有 beam 都结束了
            if len(new_beams) == 0:
                break

            # 按 score 从高到低排序，保留 beam_size 个
            new_beams = sorted(
                new_beams,
                key=lambda x: x["score"],
                reverse=True,
            )

            beams = new_beams[:beam_size]

        completed.extend(beams)

        # 选分数最高的完整路径
        best_beam = sorted(
            completed,
            key=lambda x: x["score"],
            reverse=True,
        )[0]

    # 去掉 <sos> 和 <eos>
    result_ids = [
        token_id for token_id in best_beam["tokens"]
        if token_id not in [sos_id, eos_id]
    ]

    tokens = trg_vocab.decode(result_ids, remove_special=True)

    return tokens, best_beam["attentions"], best_beam["score"]

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="results/checkpoints/best_attention_multi30k.pt",
        help="模型 checkpoint 路径",
    )

    parser.add_argument(
        "--sentence",
        type=str,
        default="a man is riding a bicycle",
        help="要翻译的源语言句子",
    )

    parser.add_argument(
        "--max_len",
        type=int,
        default=30,
        help="最大生成长度",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="greedy",
        choices=["greedy", "beam"],
        help="解码方法：greedy 或 beam",
    )

    parser.add_argument(
        "--beam_size",
        type=int,
        default=3,
        help="Beam Search 的 beam size",
    )

    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"找不到 checkpoint: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, src_vocab, trg_vocab, model_type = load_model(
        checkpoint_path=checkpoint_path,
        device=device,
    )

    if args.method == "greedy":
        output_tokens, attention_history = greedy_decode(
            model=model,
            model_type=model_type,
            sentence=args.sentence,
            src_vocab=src_vocab,
            trg_vocab=trg_vocab,
            device=device,
            max_len=args.max_len,
        )
        beam_score = None

    else:
        output_tokens, attention_history, beam_score = beam_search_decode(
            model=model,
            model_type=model_type,
            sentence=args.sentence,
            src_vocab=src_vocab,
            trg_vocab=trg_vocab,
            device=device,
            beam_size=args.beam_size,
            max_len=args.max_len,
        )

    print("模型类型:", model_type)
    print("解码方法:", args.method)
    print("输入句子:", args.sentence)
    print("翻译结果:", " ".join(output_tokens))

    if beam_score is not None:
        print("beam score:", beam_score)

    if model_type == "attention":
        print("attention steps:", len(attention_history))


if __name__ == "__main__":
    main()
