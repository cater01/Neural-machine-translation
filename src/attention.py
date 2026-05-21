import torch
import torch.nn as nn


class BahdanauAttention(nn.Module):
    """
    Bahdanau Attention，也叫 additive attention。

    输入：
    decoder_hidden: [1, batch_size, hidden_dim]
    encoder_outputs: [batch_size, src_len, hidden_dim]

    输出：
    attention_weights: [batch_size, src_len]
    """

    def __init__(self, hidden_dim):
        super().__init__()

        self.attn = nn.Linear(hidden_dim * 2, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, decoder_hidden, encoder_outputs):
        # decoder_hidden: [1, batch_size, hidden_dim]
        # encoder_outputs: [batch_size, src_len, hidden_dim]

        batch_size = encoder_outputs.shape[0]
        src_len = encoder_outputs.shape[1]

        # 取最后一层 hidden
        decoder_hidden = decoder_hidden[-1]
        # decoder_hidden: [batch_size, hidden_dim]

        # 把 decoder_hidden 复制 src_len 次，方便和每个 encoder output 比较
        decoder_hidden = decoder_hidden.unsqueeze(1).repeat(1, src_len, 1)
        # decoder_hidden: [batch_size, src_len, hidden_dim]

        # 拼接 decoder_hidden 和 encoder_outputs
        energy = torch.tanh(
            self.attn(torch.cat((decoder_hidden, encoder_outputs), dim=2))
        )
        # energy: [batch_size, src_len, hidden_dim]

        attention_scores = self.v(energy).squeeze(2)
        # attention_scores: [batch_size, src_len]

        attention_weights = torch.softmax(attention_scores, dim=1)
        # attention_weights: [batch_size, src_len]

        return attention_weights


if __name__ == "__main__":
    batch_size = 4
    src_len = 6
    hidden_dim = 128

    attention = BahdanauAttention(hidden_dim)

    decoder_hidden = torch.randn(1, batch_size, hidden_dim)
    encoder_outputs = torch.randn(batch_size, src_len, hidden_dim)

    weights = attention(decoder_hidden, encoder_outputs)

    print("attention weights shape:", weights.shape)
    print("每个样本 attention 权重之和:", weights.sum(dim=1))

    assert weights.shape == (batch_size, src_len)
    print("Attention 测试通过。")