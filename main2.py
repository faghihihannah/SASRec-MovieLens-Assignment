"""SASRec on MovieLens 1M (Kang & McAuley, ICDM 2018).

Run with `python main2.py [flags]`. Each run appends a JSON record with the
final test metrics to experiment_results.txt and overwrites
sasrec_best_model.pth with the best-validation weights.
"""

import argparse
import copy
import json
import random
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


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
    p.add_argument('--eval_users',  type=int, default=0,
                   help='subsample N users during evaluation (0 = all users). '
                        'Use a small value during training for fast validation.')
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


def load_data(fname: str):
    """Read ratings.dat, drop ratings < 4, drop users with < 5 positives,
    re-index items to 1..N (0 = padding), sort each user's history by
    timestamp, then leave-one-out split into (train, val, test)."""
    df = pd.read_table(fname, sep='::', header=None, engine='python',
                       names=['u', 'i', 'r', 't'])
    df = df[df['r'] >= 4]

    counts = df.groupby('u').size()
    df = df[df['u'].isin(counts[counts >= 5].index)]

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


class SASRecBlock(nn.Module):
    """Pre-LayerNorm self-attention block (causal MHA + position-wise FFN,
    each with a residual). Hand-written so the same code path runs for any
    num_heads -- nn.TransformerEncoderLayer's fused fast path mishandles the
    combination of causal mask + key-padding mask in eval mode."""

    def __init__(self, hidden_units: int, num_heads: int, dropout_rate: float):
        super().__init__()
        assert hidden_units % num_heads == 0, \
            f"hidden_units ({hidden_units}) must be divisible by num_heads ({num_heads})"
        self.num_heads = num_heads
        self.head_dim  = hidden_units // num_heads
        self.scale     = self.head_dim ** -0.5

        self.attn_norm     = nn.LayerNorm(hidden_units, eps=1e-8)
        self.qkv           = nn.Linear(hidden_units, hidden_units * 3)
        self.attn_proj     = nn.Linear(hidden_units, hidden_units)
        self.attn_dropout  = nn.Dropout(dropout_rate)
        self.resid_dropout = nn.Dropout(dropout_rate)

        self.ffn_norm = nn.LayerNorm(hidden_units, eps=1e-8)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_units, hidden_units),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_units, hidden_units),
            nn.Dropout(dropout_rate),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # attn_mask is [B, 1, L, L] bool, True blocks the (q, k) pair.
        B, L, H = x.shape
        h = self.attn_norm(x)
        qkv = self.qkv(h).view(B, L, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) * self.scale
        scores = scores.masked_fill(attn_mask, float('-inf'))
        attn = F.softmax(scores, dim=-1)
        # All-padding queries give a row of -inf -> softmax NaN. Replace with 0;
        # those positions are masked out of the loss anyway.
        attn = torch.nan_to_num(attn, nan=0.0)
        attn = self.attn_dropout(attn)

        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(B, L, H)
        out = self.resid_dropout(self.attn_proj(out))
        x = x + out
        x = x + self.ffn(self.ffn_norm(x))
        return x


class SASRec(nn.Module):
    """Item + position embeddings, a stack of causal self-attention blocks,
    and a tied scoring head (dot product against the item embedding table)."""

    def __init__(self, item_count, max_len, hidden_units, num_blocks,
                 num_heads, dropout_rate, device):
        super().__init__()
        self.device  = device
        self.max_len = max_len

        self.item_emb = nn.Embedding(item_count + 1, hidden_units, padding_idx=0)
        self.pos_emb  = nn.Embedding(max_len, hidden_units)
        self.emb_dropout = nn.Dropout(p=dropout_rate)

        self.attention_layers = nn.ModuleList([
            SASRecBlock(hidden_units, num_heads, dropout_rate)
            for _ in range(num_blocks)
        ])
        self.last_layernorm = nn.LayerNorm(hidden_units, eps=1e-8)

        nn.init.xavier_normal_(self.item_emb.weight.data[1:])
        nn.init.xavier_normal_(self.pos_emb.weight.data)

    def forward(self, log_seqs_np: np.ndarray) -> torch.Tensor:
        seqs_t = torch.LongTensor(log_seqs_np).to(self.device)
        x = self.item_emb(seqs_t)
        positions = torch.arange(log_seqs_np.shape[1], device=self.device).unsqueeze(0)
        x = self.emb_dropout(x + self.pos_emb(positions))

        L = log_seqs_np.shape[1]
        causal = torch.triu(torch.ones(L, L, device=self.device, dtype=torch.bool),
                            diagonal=1)
        pad = torch.from_numpy(log_seqs_np == 0).to(self.device)
        attn_mask = causal[None, None, :, :] | pad[:, None, None, :]

        for layer in self.attention_layers:
            x = layer(x, attn_mask)
        return self.last_layernorm(x)

    def predict(self, log_seqs_np, candidate_items):
        feat = self.forward(log_seqs_np)[:, -1, :]
        cand_emb = self.item_emb(torch.LongTensor(candidate_items).to(self.device))
        return cand_emb.matmul(feat.unsqueeze(-1)).squeeze(-1)


def evaluate(model, train, val, test, itemnum, args, mode='test'):
    """Full-ranking eval. Score the held-out item against the whole catalogue,
    mask items already in the user's history, and report Recall@{10,20} and
    NDCG@{10,20} averaged over all users (or over args.eval_users users if
    that flag is > 0)."""
    model.eval()
    eval_dict = test if mode == 'test' else val
    ks = [10, 20]
    metrics = {f'Recall@{k}': 0.0 for k in ks}
    metrics.update({f'NDCG@{k}': 0.0 for k in ks})

    users = list(eval_dict.keys())
    if args.eval_users and args.eval_users < len(users):
        users = random.sample(users, args.eval_users)
    n_used = 0
    bs = args.batch_size

    for start in range(0, len(users), bs):
        batch_users = users[start:start + bs]
        seqs, gts, masks_per_user = [], [], []
        for u in batch_users:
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
            gt = eval_dict[u][0]
            seqs.append(seq)
            gts.append(gt)
            interacted = set(train[u]) | set(val[u]) | set(test[u])
            masks_per_user.append(list(interacted - {gt}))

        if not seqs:
            continue

        seqs_np = np.stack(seqs)
        with torch.no_grad():
            hidden = model.forward(seqs_np)[:, -1, :]
            scores = hidden @ model.item_emb.weight.T
            scores[:, 0] = float('-inf')                # padding row
            for i, mask_items in enumerate(masks_per_user):
                if mask_items:
                    scores[i, mask_items] = float('-inf')
            gt_idx = torch.LongTensor(gts).to(scores.device).unsqueeze(1)
            gt_scores = scores.gather(1, gt_idx)
            ranks = (scores > gt_scores).sum(dim=1).cpu().numpy()

        for r in ranks:
            for k in ks:
                if r < k:
                    metrics[f'Recall@{k}'] += 1
                    metrics[f'NDCG@{k}']   += 1.0 / np.log2(r + 2)
            n_used += 1

    for key in metrics:
        metrics[key] /= max(n_used, 1)
    return metrics


def build_batch(users, train, itemnum, maxlen):
    """Produce (seq, pos, neg) arrays of length maxlen for each user, where
    seq[i] is the input item, pos[i] the next-item target, and neg[i] a
    random item not in the user's history."""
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
            hidden = model(seq)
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
