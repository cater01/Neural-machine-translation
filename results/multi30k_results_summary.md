| 实验 | 数据集 | 训练规模 | 模型 | 解码方式 | BLEU |
| --- | --- | --- | --- | --- | --- |
| Baseline | Multi30K En-De 子集 | train=3000, valid=500 | Seq2Seq without Attention | Greedy | 2.0571 |
| Attention | Multi30K En-De 子集 | train=3000, valid=500 | Seq2Seq with Attention | Greedy | 12.4221 |
| Attention + Beam | Multi30K En-De 子集 | train=3000, valid=500 | Seq2Seq with Attention | Beam Search, beam=3 | 13.3833 |
| H128-D0.2 | Multi30K En-De 子集 | train=3000, valid=500 | Attention | Greedy | 9.8307 |
| H256-D0.2 | Multi30K En-De 子集 | train=3000, valid=500 | Attention | Greedy | 12.4221 |
| H256-D0.1 | Multi30K En-De 子集 | train=3000, valid=500 | Attention | Greedy | 10.9163 |
| H256-D0.3 | Multi30K En-De 子集 | train=3000, valid=500 | Attention | Greedy | 10.3784 |