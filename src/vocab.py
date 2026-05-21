from collections import Counter
import json


class Vocab:
    """
    词表类：
    负责 token 和 id 之间的互相转换。
    """

    def __init__(self, min_freq=1):
        self.min_freq = min_freq

        # 四个特殊 token
        self.pad_token = "<pad>"
        self.sos_token = "<sos>"
        self.eos_token = "<eos>"
        self.unk_token = "<unk>"

        self.special_tokens = [
            self.pad_token,
            self.sos_token,
            self.eos_token,
            self.unk_token,
        ]

        # token -> id
        self.token_to_id = {}

        # id -> token
        self.id_to_token = {}

        # 初始化特殊 token
        for token in self.special_tokens:
            self.add_token(token)

    def add_token(self, token):
        """
        向词表中添加一个 token。
        如果 token 已经存在，则不重复添加。
        """
        if token not in self.token_to_id:
            idx = len(self.token_to_id)
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token

    def tokenize(self, sentence):
        """
        最简单的分词方式：按空格切分。
        对 toy 数据和 Multi30K 英德数据，先这样处理就够。
        """
        return sentence.strip().split()

    def build_from_sentences(self, sentences):
        """
        根据句子列表构建词表。
        """
        counter = Counter()

        for sentence in sentences:
            tokens = self.tokenize(sentence)
            counter.update(tokens)

        for token, freq in counter.items():
            if freq >= self.min_freq:
                self.add_token(token)

    def encode(self, sentence, add_sos=False, add_eos=False):
        """
        把一句话转换成 id 序列。

        例如：
        "i am a student" -> [4, 5, 6, 7]

        目标语言句子通常需要：
        add_sos=True, add_eos=True
        """
        tokens = self.tokenize(sentence)
        ids = []

        if add_sos:
            ids.append(self.token_to_id[self.sos_token])

        for token in tokens:
            token_id = self.token_to_id.get(
                token,
                self.token_to_id[self.unk_token]
            )
            ids.append(token_id)

        if add_eos:
            ids.append(self.token_to_id[self.eos_token])

        return ids

    def decode(self, ids, remove_special=True):
        """
        把 id 序列转换回 token 序列。
        """
        tokens = []

        for idx in ids:
            token = self.id_to_token.get(int(idx), self.unk_token)

            if remove_special and token in self.special_tokens:
                continue

            tokens.append(token)

        return tokens

    def save(self, path):
        """
        保存词表到 json 文件。
        """
        data = {
            "min_freq": self.min_freq,
            "token_to_id": self.token_to_id,
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        """
        从 json 文件加载词表。
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        vocab = cls(min_freq=data.get("min_freq", 1))
        vocab.token_to_id = data["token_to_id"]
        vocab.id_to_token = {
            int(idx): token for token, idx in vocab.token_to_id.items()
        }

        return vocab

    def __len__(self):
        """
        返回词表大小。
        这样就可以使用 len(vocab)。
        """
        return len(self.token_to_id)


if __name__ == "__main__":
    sentences = [
        "i am a student",
        "you are a teacher",
        "i like books",
    ]

    vocab = Vocab()
    vocab.build_from_sentences(sentences)

    print("词表大小:", len(vocab))
    print("token_to_id:", vocab.token_to_id)

    ids = vocab.encode("i am a student")
    print("编码结果:", ids)

    tokens = vocab.decode(ids)
    print("解码结果:", tokens)

    target_ids = vocab.encode("i am a student", add_sos=True, add_eos=True)
    print("目标句子编码:", target_ids)
    print("目标句子解码:", vocab.decode(target_ids, remove_special=False))