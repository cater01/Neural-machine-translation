import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from src.dataset import read_tsv_parallel, build_vocabs_from_pairs, build_dataloader
from src.model import Encoder, AttentionDecoder, AttentionSeq2Seq
from src.attention import BahdanauAttention
from src.train_attention_multi30k import train_one_epoch, evaluate_loss


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--embedding_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--teacher_forcing_ratio", type=float, default=0.5)
    parser.add_argument("--train_limit", type=int, default=3000)
    parser.add_argument("--valid_limit", type=int, default=500)

    args = parser.parse_args()

    train_path = "data/multi30k/train.tsv"
    valid_path = "data/multi30k/valid.tsv"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device)

    train_pairs = read_tsv_parallel(train_path)
    valid_pairs = read_tsv_parallel(valid_path)

    if args.train_limit > 0:
        train_pairs = train_pairs[:args.train_limit]
    if args.valid_limit > 0:
        valid_pairs = valid_pairs[:args.valid_limit]

    print("训练集样本数:", len(train_pairs))
    print("验证集样本数:", len(valid_pairs))

    src_vocab, trg_vocab = build_vocabs_from_pairs(train_pairs)

    print("源语言词表大小:", len(src_vocab))
    print("目标语言词表大小:", len(trg_vocab))

    vocab_dir = Path(f"results/vocabs_attention_multi30k_{args.run_name}")
    vocab_dir.mkdir(parents=True, exist_ok=True)

    src_vocab.save(vocab_dir / "src_vocab.json")
    trg_vocab.save(vocab_dir / "trg_vocab.json")

    train_loader = build_dataloader(
        train_pairs,
        src_vocab,
        trg_vocab,
        batch_size=args.batch_size,
        shuffle=True,
    )

    valid_loader = build_dataloader(
        valid_pairs,
        src_vocab,
        trg_vocab,
        batch_size=args.batch_size,
        shuffle=False,
    )

    input_dim = len(src_vocab)
    output_dim = len(trg_vocab)

    encoder = Encoder(
        input_dim=input_dim,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    )

    attention = BahdanauAttention(hidden_dim=args.hidden_dim)

    decoder = AttentionDecoder(
        output_dim=output_dim,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        attention=attention,
        dropout=args.dropout,
    )

    model = AttentionSeq2Seq(
        encoder=encoder,
        decoder=decoder,
        device=device,
    ).to(device)

    trg_pad_id = trg_vocab.token_to_id[trg_vocab.pad_token]
    criterion = nn.CrossEntropyLoss(ignore_index=trg_pad_id)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    checkpoint_dir = Path("results/checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / f"best_attention_multi30k_{args.run_name}.pt"
    log_path = Path(f"results/train_attention_multi30k_{args.run_name}_log.json")

    best_valid_loss = float("inf")

    logs = {
        "train_loss": [],
        "valid_loss": [],
        "config": {
            "run_name": args.run_name,
            "dataset": "Multi30K subset",
            "train_limit": args.train_limit,
            "valid_limit": args.valid_limit,
            "model": "Seq2Seq with Bahdanau Attention",
            "embedding_dim": args.embedding_dim,
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "learning_rate": args.lr,
            "teacher_forcing_ratio": args.teacher_forcing_ratio,
        },
    }

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            teacher_forcing_ratio=args.teacher_forcing_ratio,
        )

        valid_loss = evaluate_loss(
            model=model,
            dataloader=valid_loader,
            criterion=criterion,
            device=device,
        )

        logs["train_loss"].append(train_loss)
        logs["valid_loss"].append(valid_loss)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Valid Loss: {valid_loss:.4f}"
        )

        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss

            checkpoint = {
                "model_type": "attention",
                "model_state_dict": model.state_dict(),
                "input_dim": input_dim,
                "output_dim": output_dim,
                "embedding_dim": args.embedding_dim,
                "hidden_dim": args.hidden_dim,
                "dropout": args.dropout,
                "src_vocab_path": str(vocab_dir / "src_vocab.json"),
                "trg_vocab_path": str(vocab_dir / "trg_vocab.json"),
                "best_valid_loss": best_valid_loss,
            }

            torch.save(checkpoint, checkpoint_path)
            print(f"保存 checkpoint: {checkpoint_path}")

        with log_path.open("w", encoding="utf-8") as f:
            json.dump(logs, f, ensure_ascii=False, indent=2)

    print("训练完成")
    print("best valid loss:", best_valid_loss)
    print("checkpoint:", checkpoint_path)
    print("log:", log_path)


if __name__ == "__main__":
    main()
