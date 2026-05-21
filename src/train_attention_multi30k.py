import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from src.dataset import (
    read_tsv_parallel,
    build_vocabs_from_pairs,
    build_dataloader,
)
from src.model import Encoder, AttentionDecoder, AttentionSeq2Seq
from src.attention import BahdanauAttention


def calculate_loss(outputs, trg, criterion):
    """
    计算 Attention Seq2Seq 的 loss。

    outputs: [batch_size, trg_len, trg_vocab_size]
    trg:     [batch_size, trg_len]

    trg[:, 0] 是 <sos>，不需要预测，所以跳过第 0 个位置。
    """
    output_dim = outputs.shape[-1]

    outputs = outputs[:, 1:, :].reshape(-1, output_dim)
    trg = trg[:, 1:].reshape(-1)

    loss = criterion(outputs, trg)

    return loss


def train_one_epoch(model, dataloader, optimizer, criterion, device, teacher_forcing_ratio):
    """
    训练一个 epoch。
    """
    model.train()

    total_loss = 0.0

    progress_bar = tqdm(dataloader, desc="Training Attention", leave=False)

    for batch in progress_bar:
        src = batch["src"].to(device)
        trg = batch["trg"].to(device)

        optimizer.zero_grad()

        outputs, attentions = model(
            src,
            trg,
            teacher_forcing_ratio=teacher_forcing_ratio,
        )

        loss = calculate_loss(outputs, trg, criterion)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item()

        progress_bar.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(dataloader)

    return avg_loss


def evaluate_loss(model, dataloader, criterion, device):
    """
    在验证集上计算 loss。
    验证时不使用 teacher forcing。
    """
    model.eval()

    total_loss = 0.0

    with torch.no_grad():
        for batch in dataloader:
            src = batch["src"].to(device)
            trg = batch["trg"].to(device)

            outputs, attentions = model(
                src,
                trg,
                teacher_forcing_ratio=0.0,
            )

            loss = calculate_loss(outputs, trg, criterion)

            total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)

    return avg_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_limit", type=int, default=0)
    parser.add_argument("--valid_limit", type=int, default=0)
    args = parser.parse_args()

    # ========== 1. 基本配置 ==========
    train_path = "data/multi30k/train.tsv"
    valid_path = "data/multi30k/valid.tsv"

    batch_size = 16
    embedding_dim = 128
    hidden_dim = 256
    dropout = 0.2
    learning_rate = 0.001
    num_epochs = 5
    teacher_forcing_ratio = 0.5

    checkpoint_dir = Path("results/checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    vocab_dir = Path("results/vocabs_attention_multi30k")

    vocab_dir.mkdir(parents=True, exist_ok=True)

    log_path = Path("results/train_attention_multi30k_log.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("使用设备:", device)

    # ========== 2. 读取数据 ==========
    train_pairs = read_tsv_parallel(train_path)
    valid_pairs = read_tsv_parallel(valid_path)

    if args.train_limit > 0:
        train_pairs = train_pairs[:args.train_limit]
    if args.valid_limit > 0:
        valid_pairs = valid_pairs[:args.valid_limit]

    print("训练集样本数:", len(train_pairs))
    print("验证集样本数:", len(valid_pairs))

    # ========== 3. 构建词表 ==========
    src_vocab, trg_vocab = build_vocabs_from_pairs(train_pairs)

    print("源语言词表大小:", len(src_vocab))
    print("目标语言词表大小:", len(trg_vocab))

    src_vocab.save(vocab_dir / "src_vocab.json")
    trg_vocab.save(vocab_dir / "trg_vocab.json")

    # ========== 4. 构建 DataLoader ==========
    train_loader = build_dataloader(
        train_pairs,
        src_vocab,
        trg_vocab,
        batch_size=batch_size,
        shuffle=True,
    )

    valid_loader = build_dataloader(
        valid_pairs,
        src_vocab,
        trg_vocab,
        batch_size=batch_size,
        shuffle=False,
    )

    # ========== 5. 创建 Attention 模型 ==========
    input_dim = len(src_vocab)
    output_dim = len(trg_vocab)

    encoder = Encoder(
        input_dim=input_dim,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
    )

    attention = BahdanauAttention(hidden_dim=hidden_dim)

    decoder = AttentionDecoder(
        output_dim=output_dim,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        attention=attention,
        dropout=dropout,
    )

    model = AttentionSeq2Seq(
        encoder=encoder,
        decoder=decoder,
        device=device,
    ).to(device)

    # ========== 6. loss 和优化器 ==========
    trg_pad_id = trg_vocab.token_to_id[trg_vocab.pad_token]

    criterion = nn.CrossEntropyLoss(ignore_index=trg_pad_id)

    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    # ========== 7. 开始训练 ==========
    best_valid_loss = float("inf")

    train_logs = {
        "train_loss": [],
        "valid_loss": [],
        "config": {
            "model": "Seq2Seq with Bahdanau Attention",
            "batch_size": batch_size,
            "embedding_dim": embedding_dim,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "learning_rate": learning_rate,
            "num_epochs": num_epochs,
            "teacher_forcing_ratio": teacher_forcing_ratio,
            "train_limit": args.train_limit,
            "valid_limit": args.valid_limit,
        },
    }

    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            teacher_forcing_ratio=teacher_forcing_ratio,
        )

        valid_loss = evaluate_loss(
            model=model,
            dataloader=valid_loader,
            criterion=criterion,
            device=device,
        )

        train_logs["train_loss"].append(train_loss)
        train_logs["valid_loss"].append(valid_loss)

        print(
            f"Epoch {epoch:02d}/{num_epochs} | "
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
                "embedding_dim": embedding_dim,
                "hidden_dim": hidden_dim,
                "dropout": dropout,
                "src_vocab_path": str(vocab_dir / "src_vocab.json"),
                "trg_vocab_path": str(vocab_dir / "trg_vocab.json"),
                "best_valid_loss": best_valid_loss,
            }

            torch.save(checkpoint, checkpoint_dir / "best_attention_multi30k.pt")
            print(f"保存 best attention checkpoint，valid loss = {best_valid_loss:.4f}")

        with log_path.open("w", encoding="utf-8") as f:
            json.dump(train_logs, f, ensure_ascii=False, indent=2)

    print("Attention 模型训练完成。")
    print("best valid loss:", best_valid_loss)
    print("checkpoint 路径:", checkpoint_dir / "best_attention_multi30k.pt")
    print("训练日志路径:", log_path)


if __name__ == "__main__":
    main()
