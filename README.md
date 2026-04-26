# SASRec on MovieLens 1M

PyTorch implementation of **Self-Attentive Sequential Recommendation**
(Kang & McAuley, ICDM 2018) evaluated on the MovieLens 1M dataset.

## Repository layout

```
.
├── main2.py                  Main runnable script (model + training + eval)
├── run_sweep.py              Driver that runs main2.py over several configs
├── ratings.dat               MovieLens 1M ratings (userId::movieId::rating::timestamp)
├── experiment_results.txt    JSONL log of all runs (appended to every run)
├── sasrec_best_model.pth     Best-validation weights from the last run
├── report.pdf                Experiment report (LNCS format)
└── README.md                 This file
```

## Requirements

* Python >= 3.9
* `pip install torch pandas numpy`

A CUDA GPU is not required — the default configuration trains in
~3 seconds per epoch on a modern CPU.

## Dataset

Download MovieLens 1M from
<https://grouplens.org/datasets/movielens/1m/> and place `ratings.dat`
in this directory. The file is already included here.

Preprocessing (done automatically inside `main2.py`):

1. Keep only ratings >= 4 (implicit positive feedback).
2. Drop users with fewer than 5 positive interactions.
3. Re-index items to contiguous IDs 1..N (0 reserved for padding).
4. Sort each user's history by timestamp.
5. Leave-one-out split: train = all but last two, val = second-to-last,
   test = last.

## Run a single experiment

```bash
python main2.py                                    # default config
python main2.py --hidden_units 100 --num_epochs 50
python main2.py --maxlen 200 --num_blocks 2 --num_heads 1 --tag maxlen_200
```

Useful flags:

| flag              | default | description                          |
|-------------------|---------|--------------------------------------|
| `--maxlen`        | 50      | truncated sequence length            |
| `--hidden_units`  | 50      | embedding / attention dimension      |
| `--num_blocks`    | 2       | self-attention blocks                |
| `--num_heads`     | 1       | attention heads                      |
| `--dropout_rate`  | 0.2     | dropout                              |
| `--batch_size`    | 128     | users per batch                      |
| `--lr`            | 1e-3    | Adam learning rate                   |
| `--num_epochs`    | 50      | max epochs                           |
| `--patience`      | 5       | early-stop patience on val NDCG@10   |
| `--eval_users`    | 0       | 0 = evaluate on all users; >0 = subsample (validation-time speedup) |
| `--device`        | auto    | `cuda`, `mps`, `cpu`, or `auto`      |
| `--seed`          | 42      | RNG seed                             |
| `--tag`           | default | label written to the results file    |

Each run appends one JSON record to `experiment_results.txt` and
overwrites `sasrec_best_model.pth` with the best-validation weights.

## Reproduce the full sweep

```bash
python run_sweep.py
```

This runs six configurations (baseline, blocks in {1,4}, hidden=100,
heads=2, maxlen=200) and logs all results to `experiment_results.txt`.
The sweep used in the report finishes in roughly 15 minutes on CPU.

## Evaluation protocol

For every user we score the held-out item against the entire item
catalogue. Items already in the user's history (train + val + test,
excluding the target) are masked with `-inf` so they cannot displace
the held-out target. The rank of the target is the number of items
with a strictly higher score; we report Recall@{10,20} and
NDCG@{10,20} averaged over all users.

## Reading the results file

`experiment_results.txt` is JSON Lines — one run per line. Quick look:

```bash
python - <<'PY'
import json
for line in open('experiment_results.txt'):
    line = line.strip()
    if not line or line.startswith('#'): continue
    r = json.loads(line)
    t = r['test']
    print(f"{r['tag']:12s} H={r['hidden_units']:3d} B={r['num_blocks']} "
          f"Hd={r['num_heads']} L={r['maxlen']:3d} "
          f"R@10={t['Recall@10']:.3f} N@10={t['NDCG@10']:.3f}")
PY
```
