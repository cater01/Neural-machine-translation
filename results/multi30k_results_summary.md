| 实验类别 | 实验 | 数据集 | 训练规模 | 模型 | hidden_dim | dropout | 解码方式 | BLEU | 结果文件 | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 主实验 | Baseline | Multi30K En-De | train=full, valid=full | Seq2Seq without Attention | 256 | 0.2 | Greedy | 16.0002 | multi30k_baseline_greedy.txt | ok |
| 主实验 | Attention | Multi30K En-De | train=full, valid=full | Seq2Seq with Attention | 256 | 0.2 | Greedy | 25.2971 | multi30k_attention_greedy.txt | ok |
| 主实验 | Attention + Beam | Multi30K En-De | train=full, valid=full | Seq2Seq with Attention | 256 | 0.2 | Beam Search, beam=3 | 26.9628 | multi30k_attention_beam3.txt | ok |
| 参数实验 | H128-D0.2 | Multi30K En-De | train=full, valid=full | Seq2Seq with Attention | 128 | 0.2 | Greedy | 24.0372 | multi30k_attention_h128_d02_full_greedy.txt | ok |
| 参数实验 | H256-D0.2 | Multi30K En-De | train=full, valid=full | Seq2Seq with Attention | 256 | 0.2 | Greedy | 25.2971 | multi30k_attention_greedy.txt | ok |
| 参数实验 | H256-D0.1 | Multi30K En-De | train=full, valid=full | Seq2Seq with Attention | 256 | 0.1 | Greedy | 25.1699 | multi30k_attention_h256_d01_full_greedy.txt | ok |
| 参数实验 | H256-D0.3 | Multi30K En-De | train=full, valid=full | Seq2Seq with Attention | 256 | 0.3 | Greedy | 24.4356 | multi30k_attention_h256_d03_full_greedy.txt | ok |