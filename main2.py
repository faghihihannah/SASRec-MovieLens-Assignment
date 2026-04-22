"""
SASRec on MovieLens 1M.
Implements Self-Attentive Sequential Recommendation (Kang & McAuley, 2018).

Usage:
    python main2.py                                 # single run with default config
    python main2.py --hidden_units 64 --num_blocks 2 --num_heads 2 --maxlen 100

Outputs:
    sasrec_best_model.pth        # best-val weights
    experiment_results.txt       # appended test metrics for every run
"""

import argparse
import copy
import json
import os
import random
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 1. CONFIG
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_path',   default='ratings.dat')
    p.add_argument('--maxlen',      type=int, default=50)
    p.add_argument('--hidden_units',type=int, default=50)
    p.add_argument('--num_blocks',  type=int, default=2)
    p.add_argument('--num_heads',   type=int, default=1)
    p.add_argument('--dropout_rate',type=float, default=0.2)
    p.add_argument('--batch_size',  type=int, default=128)
    p.add_argument('--lr',          type=float, default=1e-3)
    p.add_argument('--num_epochs',  type=int, default=50)
    p.add_argument('--patience',    type=int, default=5)
    p.add_argument('--num_neg_eval',type=int, default=100)
    p.add_argument('--eval_users',  type=int, default=500)
    p.add_argument('--seed',        type=int, default=42)
    p.add_argument('--device',      default='auto')
    p.add_argument('--tag',         default='default',
                   help='label added to experiment_results.txt')
    return p.parse_args()


def pick_device(flag: str) -> str:
    if flag != 'auto':
        return flag
    if torch.cuda.is_available():
        return 'cuda'
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 2. DATA PREPROCESSING
# ---------------------------------------------------------------------------
def load_data(fname: str):
    """
    Loads MovieLens 1M ratings file, converts to implicit feedback
    (rating >= 4), filters users with < 5 interactions, builds
    chronologically ordered per-user sequences, and does a
    leave-one-out split (train / val / test).
    """
    df = pd.read_table(fname, sep='::', header=None, engine='python',
                       names=['u', 'i', 'r', 't'])
    df = df[df['r'] >= 4]                                       # implicit feedback

    counts = df.groupby('u').size()
    df = df[df['u'].isin(counts[counts >= 5].index)]             # min 5 interactions

    item_map = {old: i + 1 for i, old in enumerate(df['i'].unique())}
    df['i'] = df['i'].map(item_map)
    df = df.sort_values(by=['u', 't'])

    User = defaultdict(list)
    for u, i in zip(df['u'], df['i']):
        User[u].append(i)

    itemnum = len(item_map)
    train, val, test = {}, {}, {}
    for u, seq in User.items():
        train[u] = seq[:-2]
        val[u]   = [seq[-2]]
        test[u]  = [seq[-1]]

    usernum = len(User)
    return train, val, test, usernum, itemnum


# ---------------------------------------------------------------------------
# 3. SASREC MODEL
# ---------------------------------------------------------------------------
class SASRec(nn.Module):
    """
    Item + positional embeddings -> stack of self-attention blocks with
    a causal mask -> per-position hidden state used to score candidate
    items via dot product against the shared item embedding table.
    """
    def __init__(self, item_count, max_len, hidden_units, num_blocks,
                 num_heads, dropout_rate, device):
        super().__init__()
        self.device = device
        self.max_len = max_len

        self.item_emb = nn.Embedding(item_count + 1, hidden_units, padding_idx=0)
        self.pos_emb  = nn.Embedding(max_len, hidden_units)
        self.emb_dropout = nn.Dropout(p=dropout_rate)

        # Pre-LayerNorm matches the original SASRec paper.
        self.attention_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_units,
                nhead=num_heads,
                dim_feedforward=hidden_units,
                dropout=dropout_rate,
                activation='relu',
                batch_first=True,
                norm_first=True,
            ) for _ in range(num_blocks)
        ])
        self.last_layernorm = nn.LayerNorm(hidden_units, eps=1e-8)

        # Xavier init on embeddings (keep pad row at zero).
        nn.init.xavier_normal_(self.item_emb.weight.data[1:])
        nn.init.xavier_normal_(self.pos_emb.weight.data)

    def forward(self, log_seqs_np: np.ndarray) -> torch.Tensor:
        seqs_t = torch.LongTensor(log_seqs_np).to(self.device)
        x = self.item_emb(seqs_t)
        positions = torch.arange(log_seqs_np.shape[1], device=self.device).unsqueeze(0)
        x = self.emb_dropout(x + self.pos_emb(positions))

        pad_mask = torch.BoolTensor(log_seqs_np == 0).to(self.device)
        sz = log_seqs_np.shape[1]
        causal_mask = torch.triu(torch.ones(sz, sz, device=self.device),
                                 diagonal=1).bool()

        for layer in self.attention_layers:
            x = layer(x, src_mask=causal_mask, src_key_padding_mask=pad_mask)
        return self.last_layernorm(x)

    def predict(self, log_seqs_np, candidate_items):
        feat = self.forward(log_seqs_np)[:, -1, :]
        cand_emb = self.item_emb(torch.LongTensor(candidate_items).to(self.device))
        return cand_emb.matmul(feat.unsqueeze(-1)).squeeze(-1)


# ---------------------------------------------------------------------------
# 4. EVALUATION  (Recall@10/20, NDCG@10/20)
# ---------------------------------------------------------------------------
def evaluate(model, train, val, test, itemnum, args, mode='test'):
    """
    For every sampled user we rank the held-out item against
    `args.num_neg_eval` random negatives (standard SASRec protocol).
    """
    model.eval()
    eval_dict = test if mode == 'test' else val
    ks = [10, 20]
    metrics = {f'Recall@{k}': 0.0 for k in ks}
    metrics.update({f'NDCG@{k}': 0.0 for k in ks})

    users = list(eval_dict.keys())
    sample = random.sample(users, min(len(users), args.eval_users))
    n_used = 0

    for u in sample:
        if len(train[u]) < 1:
            continue

        history = train[u] + (val[u] if mode == 'test' else [])
        seq = np.zeros([args.maxlen], dtype=np.int32)
        idx = args.maxlen - 1
        for it in reversed(history):
            seq[idx] = it
            idx -= 1
            if idx == -1:
                break

        ground_truth = eval_dict[u][0]
        rated = set(train[u] + val[u] + test[u])
        candidates = [ground_truth]
        while len(candidates) < args.num_neg_eval + 1:
            t = np.random.randint(1, itemnum + 1)
            if t not in rated:
                candidates.append(t)

        with torch.no_grad():
            scores = -model.predict(np.array([seq]), np.array(candidates))[0]
            rank = scores.argsort().argsort()[0].item()

        for k in ks:
            if rank < k:
                metrics[f'Recall@{k}'] += 1
                metrics[f'NDCG@{k}']   += 1.0 / np.log2(rank + 2)
        n_used += 1

    for key in metrics:
        metrics[key] /= max(n_used, 1)
    return metrics


# ---------------------------------------------------------------------------
# 5. TRAINING (full-sequence next-item prediction with negative sampling)
# ---------------------------------------------------------------------------
def build_batch(users, train, itemnum, maxlen):
    """
    For each user produce (seq, pos, neg) arrays of length `maxlen`.
    seq[i]=input item, pos[i]=next item target, neg[i]=random unseen item.
    """
    S, P, N = [], [], []
    for u in users:
        hist = train[u]
        seen = set(hist)
        seq = np.zeros(maxlen, dtype=np.int32)
        pos = np.zeros(maxlen, dtype=np.int32)
        neg = np.zeros(maxlen, dtype=np.int32)
        nxt = hist[-1]
        idx = maxlen - 1
        for j in range(len(hist) - 2, -1, -1):
            seq[idx] = hist[j]
            pos[idx] = nxt
            n = np.random.randint(1, itemnum + 1)
            while n in seen:
                n = np.random.randint(1, itemnum + 1)
            neg[idx] = n
            nxt = hist[j]
            idx -= 1
            if idx == -1:
                break
        S.append(seq); P.append(pos); N.append(neg)
    return np.array(S), np.array(P), np.array(N)


def train_model(model, train, val, test, itemnum, args):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98))
    criterion = nn.BCEWithLogitsLoss()

    user_list = list(train.keys())
    best_ndcg, patience, best_state = 0.0, 0, None
    history = []

    for epoch in range(1, args.num_epochs + 1):
        t0 = time.time()
        model.train()
        random.shuffle(user_list)
        losses = []

        for start in range(0, len(user_list), args.batch_size):
            batch_users = user_list[start:start + args.batch_size]
            seq, pos, neg = build_batch(batch_users, train, itemnum, args.maxlen)

            optimizer.zero_grad()
            hidden = model(seq)                                           # [B,L,H]
            pos_emb = model.item_emb(torch.LongTensor(pos).to(args.device))
            neg_emb = model.item_emb(torch.LongTensor(neg).to(args.device))

            pos_logits = (hidden * pos_emb).sum(-1)
            neg_logits = (hidden * neg_emb).sum(-1)

            mask = torch.BoolTensor(pos != 0).to(args.device)
            loss = criterion(pos_logits[mask], torch.ones_like(pos_logits[mask])) \
                 + criterion(neg_logits[mask], torch.zeros_like(neg_logits[mask]))
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        val_m = evaluate(model, train, val, test, itemnum, args, mode='val')
        dt = time.time() - t0
        print(f"Epoch {epoch:02d} | loss {np.mean(losses):.4f} "
              f"| val NDCG@10 {val_m['NDCG@10']:.4f} "
              f"| val Recall@10 {val_m['Recall@10']:.4f} "
              f"| {dt:.1f}s")
        history.append({'epoch': epoch, 'loss': float(np.mean(losses)), **val_m})

        if val_m['NDCG@10'] > best_ndcg:
            best_ndcg = val_m['NDCG@10']
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
        if patience >= args.patience:
            print(f"Early stopping at epoch {epoch} (best val NDCG@10={best_ndcg:.4f}).")
            break

    return best_state, history


# ---------------------------------------------------------------------------
# 6. MAIN
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    args.device = pick_device(args.device)
    set_seed(args.seed)
    print(f"Device: {args.device}")

    train, val, test, usernum, itemnum = load_data(args.data_path)
    print(f"Users: {usernum} | Items: {itemnum} "
          f"| Avg len: {np.mean([len(v)+2 for v in train.values()]):.1f}")

    model = SASRec(itemnum, args.maxlen, args.hidden_units, args.num_blocks,
                   args.num_heads, args.dropout_rate, args.device).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    best_state, history = train_model(model, train, val, test, itemnum, args)

    model.load_state_dict(best_state)
    torch.save(best_state, 'sasrec_best_model.pth')

    test_m = evaluate(model, train, val, test, itemnum, args, mode='test')
    print("\n=== FINAL TEST METRICS ===")
    for k, v in test_m.items():
        print(f"  {k}: {v:.4f}")

    # append a machine-readable record
    record = {
        'tag': args.tag,
        'hidden_units': args.hidden_units,
        'num_blocks':   args.num_blocks,
        'num_heads':    args.num_heads,
        'maxlen':       args.maxlen,
        'dropout':      args.dropout_rate,
        'lr':           args.lr,
        'epochs_run':   len(history),
        'test':         test_m,
    }
    with open('experiment_results.txt', 'a') as f:
        f.write(json.dumps(record) + '\n')
    print("Appended result to experiment_results.txt")


if __name__ == '__main__':
    main()
