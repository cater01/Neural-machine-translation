# Multi30K English-German Neural Machine Translation

This project contains a compact neural machine translation experiment on the
Multi30K English-German dataset. It keeps the final Multi30K training,
evaluation, decoding, visualization, and demo artifacts.

## Environment

Create and activate a Python environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The code uses PyTorch. Install the PyTorch build that matches your CPU or CUDA
setup if it is not already available in your environment.

## Data

The prepared Multi30K files are stored in `data/multi30k/`:

- `train.en`, `train.de`, `train.tsv`
- `val.en`, `val.de`, `valid.tsv`
- `test2016.en`, `test2016.de`, `test.tsv`

Training uses `train.tsv`, validation uses `valid.tsv`, and evaluation uses
`test.tsv`.

By default, the training scripts use the full `train.tsv` and `valid.tsv`
files. For a quick subset run, pass `--train_limit 3000 --valid_limit 500`.

## Train Baseline Seq2Seq

```powershell
python -m src.train_multi30k
```

Quick subset run:

```powershell
python -m src.train_multi30k --train_limit 3000 --valid_limit 500
```

This writes:

- `results/checkpoints/best_seq2seq_multi30k.pt`
- `results/train_multi30k_log.json`
- `results/vocabs_multi30k/`

## Train Attention Seq2Seq

```powershell
python -m src.train_attention_multi30k
```

Quick subset run:

```powershell
python -m src.train_attention_multi30k --train_limit 3000 --valid_limit 500
```

This writes:

- `results/checkpoints/best_attention_multi30k.pt`
- `results/train_attention_multi30k_log.json`
- `results/vocabs_attention_multi30k/`

## Hidden Size And Dropout Experiments

Use the parameterized Attention training script:

```powershell
python -m src.train_attention_multi30k_param --run_name h128_d02 --hidden_dim 128 --dropout 0.2
python -m src.train_attention_multi30k_param --run_name h256_d01 --hidden_dim 256 --dropout 0.1
python -m src.train_attention_multi30k_param --run_name h256_d03 --hidden_dim 256 --dropout 0.3
```

To run the same experiments on a subset, add `--train_limit 3000 --valid_limit 500`.

The run name controls checkpoint, log, and vocabulary output names under
`results/`.

## Evaluate And Decode

Baseline greedy decoding:

```powershell
python -m src.evaluate --checkpoint results/checkpoints/best_seq2seq_multi30k.pt --test_path data/multi30k/test.tsv --method greedy --output_path results/translations/multi30k_baseline_greedy.txt
```

Attention greedy decoding:

```powershell
python -m src.evaluate --checkpoint results/checkpoints/best_attention_multi30k.pt --test_path data/multi30k/test.tsv --method greedy --output_path results/translations/multi30k_attention_greedy.txt
```

Attention with beam search:

```powershell
python -m src.evaluate --checkpoint results/checkpoints/best_attention_multi30k.pt --test_path data/multi30k/test.tsv --method beam --beam_size 3 --output_path results/translations/multi30k_attention_beam3.txt
```

Summarize BLEU results:

```powershell
python scripts\collect_bleu_results.py
```

This writes `results/multi30k_results_summary.csv` and
`results/multi30k_results_summary.md`.

## Visualize

```powershell
python -m src.visualize_multi30k
```

This writes:

- `results/figures/multi30k_loss_curve.png`
- `results/figures/multi30k_attention_heatmap.png`

## Demo Notebook

Open the notebook with Jupyter:

```powershell
jupyter notebook notebooks\demo.ipynb
```

If the notebook needs to be regenerated:

```powershell
python scripts\create_demo_notebook.py
```

## Archive

Toy experiments, old toy outputs, Python cache files, and the raw downloaded
Multi30K dataset copy were moved to `_archive/cleanup_before_multi30k_final/`.
