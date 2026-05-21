import random

import torch
import torch.nn as nn

from src.dataset import read_tsv_parallel, build_vocabs_from_pairs, build_dataloader
from src.attention import BahdanauAttention

class Encoder(nn.Module):
    """
    Encoder 编码器。

    作用：
    把源语言句子 src 编码成 hidden state。

    输入：
    src: [batch_size, src_len]

    输出：
    outputs: [batch_size, src_len, hidden_dim]
    hidden:  [1, batch_size, hidden_dim]
    """

    def __init__(self, input_dim, embedding_dim, hidden_dim, dropout=0.1):
        super().__init__()

        self.embedding = nn.Embedding(input_dim, embedding_dim)

        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        # src: [batch_size, src_len]

        embedded = self.embedding(src)
        # embedded: [batch_size, src_len, embedding_dim]

        embedded = self.dropout(embedded)

        outputs, hidden = self.gru(embedded)
        # outputs: [batch_size, src_len, hidden_dim]
        # hidden:  [1, batch_size, hidden_dim]

        return outputs, hidden


class Decoder(nn.Module):
    """
    Decoder 解码器。

    作用：
    根据上一步输入 token 和 hidden state，预测下一个目标语言 token。

    输入：
    input_token: [batch_size]
    hidden:      [1, batch_size, hidden_dim]

    输出：
    prediction:  [batch_size, output_dim]
    hidden:      [1, batch_size, hidden_dim]
    """

    def __init__(self, output_dim, embedding_dim, hidden_dim, dropout=0.1):
        super().__init__()

        self.output_dim = output_dim

        self.embedding = nn.Embedding(output_dim, embedding_dim)

        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

        self.fc_out = nn.Linear(hidden_dim, output_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, input_token, hidden):
        # input_token: [batch_size]
        # hidden: [1, batch_size, hidden_dim]

        input_token = input_token.unsqueeze(1)
        # input_token: [batch_size, 1]

        embedded = self.embedding(input_token)
        # embedded: [batch_size, 1, embedding_dim]

        embedded = self.dropout(embedded)

        output, hidden = self.gru(embedded, hidden)
        # output: [batch_size, 1, hidden_dim]
        # hidden: [1, batch_size, hidden_dim]

        output = output.squeeze(1)
        # output: [batch_size, hidden_dim]

        prediction = self.fc_out(output)
        # prediction: [batch_size, output_dim]

        return prediction, hidden


class Seq2Seq(nn.Module):
    """
    Seq2Seq 主模型。

    作用：
    把 Encoder 和 Decoder 连接起来。

    训练时：
    src 输入源语言句子
    trg 输入目标语言句子
    使用 teacher forcing 逐步预测目标句子
    """

    def __init__(self, encoder, decoder, device):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        """
        src: [batch_size, src_len]
        trg: [batch_size, trg_len]

        return:
        outputs: [batch_size, trg_len, trg_vocab_size]
        """

        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.output_dim

        outputs = torch.zeros(
            batch_size,
            trg_len,
            trg_vocab_size,
            device=self.device,
        )

        encoder_outputs, hidden = self.encoder(src)

        # Decoder 第一步输入永远是 <sos>
        input_token = trg[:, 0]
        # input_token: [batch_size]

        for t in range(1, trg_len):
            prediction, hidden = self.decoder(input_token, hidden)
            # prediction: [batch_size, trg_vocab_size]

            outputs[:, t, :] = prediction

            # 当前步预测概率最高的 token
            top1 = prediction.argmax(dim=1)
            # top1: [batch_size]

            # teacher forcing：
            # 一定概率使用真实 token；
            # 否则使用模型自己预测的 token。
            use_teacher_forcing = random.random() < teacher_forcing_ratio

            if use_teacher_forcing:
                input_token = trg[:, t]
            else:
                input_token = top1

        return outputs

class AttentionDecoder(nn.Module):
    """
    带 Attention 的 Decoder。

    普通 Decoder 每一步只看：
    当前输入 token + hidden

    AttentionDecoder 每一步还会看：
    encoder_outputs 经过 attention 得到的 context vector
    """

    def __init__(self, output_dim, embedding_dim, hidden_dim, attention, dropout=0.1):
        super().__init__()

        self.output_dim = output_dim
        self.attention = attention

        self.embedding = nn.Embedding(output_dim, embedding_dim)

        self.gru = nn.GRU(
            input_size=embedding_dim + hidden_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

        self.fc_out = nn.Linear(
            embedding_dim + hidden_dim * 2,
            output_dim,
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, input_token, hidden, encoder_outputs):
        # input_token: [batch_size]
        # hidden: [1, batch_size, hidden_dim]
        # encoder_outputs: [batch_size, src_len, hidden_dim]

        input_token = input_token.unsqueeze(1)
        # input_token: [batch_size, 1]

        embedded = self.dropout(self.embedding(input_token))
        # embedded: [batch_size, 1, embedding_dim]

        attention_weights = self.attention(hidden, encoder_outputs)
        # attention_weights: [batch_size, src_len]

        attention_weights_unsq = attention_weights.unsqueeze(1)
        # attention_weights_unsq: [batch_size, 1, src_len]

        context = torch.bmm(attention_weights_unsq, encoder_outputs)
        # context: [batch_size, 1, hidden_dim]

        rnn_input = torch.cat((embedded, context), dim=2)
        # rnn_input: [batch_size, 1, embedding_dim + hidden_dim]

        output, hidden = self.gru(rnn_input, hidden)
        # output: [batch_size, 1, hidden_dim]
        # hidden: [1, batch_size, hidden_dim]

        prediction_input = torch.cat(
            (
                output.squeeze(1),
                context.squeeze(1),
                embedded.squeeze(1),
            ),
            dim=1,
        )
        # prediction_input: [batch_size, hidden_dim * 2 + embedding_dim]

        prediction = self.fc_out(prediction_input)
        # prediction: [batch_size, output_dim]

        return prediction, hidden, attention_weights


class AttentionSeq2Seq(nn.Module):
    """
    带 Attention 的 Seq2Seq 主模型。
    """

    def __init__(self, encoder, decoder, device):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        # src: [batch_size, src_len]
        # trg: [batch_size, trg_len]

        batch_size = src.shape[0]
        src_len = src.shape[1]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.output_dim

        outputs = torch.zeros(
            batch_size,
            trg_len,
            trg_vocab_size,
            device=self.device,
        )

        attentions = torch.zeros(
            batch_size,
            trg_len,
            src_len,
            device=self.device,
        )

        encoder_outputs, hidden = self.encoder(src)

        input_token = trg[:, 0]

        for t in range(1, trg_len):
            prediction, hidden, attention_weights = self.decoder(
                input_token,
                hidden,
                encoder_outputs,
            )

            outputs[:, t, :] = prediction
            attentions[:, t, :] = attention_weights

            top1 = prediction.argmax(dim=1)

            use_teacher_forcing = random.random() < teacher_forcing_ratio

            if use_teacher_forcing:
                input_token = trg[:, t]
            else:
                input_token = top1

        return outputs, attentions

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_pairs = read_tsv_parallel("data/multi30k/train.tsv")

    src_vocab, trg_vocab = build_vocabs_from_pairs(train_pairs)

    dataloader = build_dataloader(
        train_pairs,
        src_vocab,
        trg_vocab,
        batch_size=4,
        shuffle=False,
    )

    batch = next(iter(dataloader))

    src = batch["src"].to(device)
    trg = batch["trg"].to(device)

    input_dim = len(src_vocab)
    output_dim = len(trg_vocab)

    embedding_dim = 64
    hidden_dim = 128
    dropout = 0.1

    encoder = Encoder(
        input_dim=input_dim,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
    )

    decoder = Decoder(
        output_dim=output_dim,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
    )

    model = Seq2Seq(
        encoder=encoder,
        decoder=decoder,
        device=device,
    ).to(device)

    outputs = model(src, trg, teacher_forcing_ratio=0.5)

    print("device:", device)
    print("src shape:", src.shape)
    print("trg shape:", trg.shape)
    print("outputs shape:", outputs.shape)
    print("目标语言词表大小:", output_dim)

    assert outputs.shape[0] == trg.shape[0]
    assert outputs.shape[1] == trg.shape[1]
    assert outputs.shape[2] == output_dim

    print("Seq2Seq forward 测试通过。")
    
    print("\n开始测试 AttentionSeq2Seq...")

    attention = BahdanauAttention(hidden_dim)

    attention_decoder = AttentionDecoder(
        output_dim=output_dim,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        attention=attention,
        dropout=dropout,
    )

    attention_model = AttentionSeq2Seq(
        encoder=encoder,
        decoder=attention_decoder,
        device=device,
    ).to(device)

    attention_outputs, attentions = attention_model(
        src,
        trg,
        teacher_forcing_ratio=0.5,
    )

    print("attention outputs shape:", attention_outputs.shape)
    print("attentions shape:", attentions.shape)

    assert attention_outputs.shape[0] == trg.shape[0]
    assert attention_outputs.shape[1] == trg.shape[1]
    assert attention_outputs.shape[2] == output_dim

    assert attentions.shape[0] == src.shape[0]
    assert attentions.shape[1] == trg.shape[1]
    assert attentions.shape[2] == src.shape[1]

    print("AttentionSeq2Seq forward 测试通过。")    
