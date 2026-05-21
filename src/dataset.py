from pathlib import Path
from typing import List, Tuple

import torch
from torch.utils.data import Dataset, DataLoader

from src.vocab import Vocab


def read_tsv_parallel(path: str) -> List[Tuple[str, str]]:
    """
    读取 toy 数据集。
    每一行格式：
    源语言句子<TAB>目标语言句子
    """
    pairs = []

    path = Path(path)

    with path.open("r", encoding="utf-8-sig") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            parts = line.split("\t")

            if len(parts) != 2:
                raise ValueError(
                    f"{path} 第 {line_num} 行不是两列，请检查是否用 Tab 分隔：{line}"
                )

            src_sentence, trg_sentence = parts
            pairs.append((src_sentence, trg_sentence))

    return pairs


def read_parallel_files(src_path: str, trg_path: str) -> List[Tuple[str, str]]:
    """
    读取 Multi30K 这类双文件平行语料。
    例如：
    train.en
    train.de

    两个文件按行对应。
    """
    pairs = []

    src_path = Path(src_path)
    trg_path = Path(trg_path)

    with src_path.open("r", encoding="utf-8-sig") as f_src, \
        trg_path.open("r", encoding="utf-8-sig") as f_trg:

        for line_num, (src_line, trg_line) in enumerate(zip(f_src, f_trg), start=1):
            src_sentence = src_line.strip()
            trg_sentence = trg_line.strip()

            if not src_sentence or not trg_sentence:
                continue

            pairs.append((src_sentence, trg_sentence))

    return pairs


class TranslationDataset(Dataset):
    """
    机器翻译数据集类。

    输入：
    pairs = [
        ("i am a student", "ich bin ein student"),
        ...
    ]

    输出：
    src_ids = [4, 5, 6, 7]
    trg_ids = [1, 4, 5, 6, 2]
    """

    def __init__(self, pairs: List[Tuple[str, str]], src_vocab: Vocab, trg_vocab: Vocab):
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.trg_vocab = trg_vocab

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src_sentence, trg_sentence = self.pairs[idx]

        src_ids = self.src_vocab.encode(src_sentence)

        # 目标语言句子要加 <sos> 和 <eos>
        trg_ids = self.trg_vocab.encode(
            trg_sentence,
            add_sos=True,
            add_eos=True
        )

        return src_ids, trg_ids


def pad_sequences(sequences: List[List[int]], pad_id: int):
    """
    把一个 batch 里的不同长度序列 padding 到同样长度。

    例如：
    [4, 5, 6]
    [7, 8]
    padding 后：
    [4, 5, 6]
    [7, 8, 0]
    """
    max_len = max(len(seq) for seq in sequences)

    padded = []
    lengths = []

    for seq in sequences:
        lengths.append(len(seq))

        pad_len = max_len - len(seq)
        padded_seq = seq + [pad_id] * pad_len
        padded.append(padded_seq)

    return torch.tensor(padded, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)


def build_collate_fn(src_pad_id: int, trg_pad_id: int):
    """
    返回一个 collate_fn，给 DataLoader 使用。
    """

    def collate_fn(batch):
        src_batch = [item[0] for item in batch]
        trg_batch = [item[1] for item in batch]

        src_tensor, src_lengths = pad_sequences(src_batch, src_pad_id)
        trg_tensor, trg_lengths = pad_sequences(trg_batch, trg_pad_id)

        return {
            "src": src_tensor,
            "trg": trg_tensor,
            "src_lengths": src_lengths,
            "trg_lengths": trg_lengths,
        }

    return collate_fn


def build_vocabs_from_pairs(train_pairs: List[Tuple[str, str]], min_freq: int = 1):
    """
    根据训练集构建源语言词表和目标语言词表。
    注意：一般只用训练集构建词表，不用 valid/test。
    """
    src_sentences = [src for src, trg in train_pairs]
    trg_sentences = [trg for src, trg in train_pairs]

    src_vocab = Vocab(min_freq=min_freq)
    trg_vocab = Vocab(min_freq=min_freq)

    src_vocab.build_from_sentences(src_sentences)
    trg_vocab.build_from_sentences(trg_sentences)

    return src_vocab, trg_vocab


def build_dataloader(
    pairs: List[Tuple[str, str]],
    src_vocab: Vocab,
    trg_vocab: Vocab,
    batch_size: int = 4,
    shuffle: bool = True,
):
    """
    构建 DataLoader。
    """
    dataset = TranslationDataset(pairs, src_vocab, trg_vocab)

    src_pad_id = src_vocab.token_to_id[src_vocab.pad_token]
    trg_pad_id = trg_vocab.token_to_id[trg_vocab.pad_token]

    collate_fn = build_collate_fn(src_pad_id, trg_pad_id)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
    )

    return dataloader


if __name__ == "__main__":
    train_path = "data/multi30k/train.tsv"

    train_pairs = read_tsv_parallel(train_path)

    print("训练样本数:", len(train_pairs))
    print("第一条样本:", train_pairs[0])

    src_vocab, trg_vocab = build_vocabs_from_pairs(train_pairs)

    print("源语言词表大小:", len(src_vocab))
    print("目标语言词表大小:", len(trg_vocab))

    dataloader = build_dataloader(
        train_pairs,
        src_vocab,
        trg_vocab,
        batch_size=4,
        shuffle=False,
    )

    batch = next(iter(dataloader))

    print("src shape:", batch["src"].shape)
    print("trg shape:", batch["trg"].shape)
    print("src_lengths:", batch["src_lengths"])
    print("trg_lengths:", batch["trg_lengths"])
    print("src batch:")
    print(batch["src"])
    print("trg batch:")
    print(batch["trg"])
