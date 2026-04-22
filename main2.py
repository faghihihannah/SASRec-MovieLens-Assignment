import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import random
import copy
from collections import defaultdict

# --- 1. CONFIGURATION ---
class Args:
    maxlen = 50
    hidden_units = 50
    num_blocks = 2
    num_heads = 1
    dropout_rate = 0.2
    batch_size = 128
    lr = 0.001
    num_epochs = 20 # With full sequence training, 20 epochs is a lot!
    patience = 5
    device = 'cpu' # Use 'mps' if you have an M1/M2/M3 Mac

args = Args()

# --- 2. DATA UTILS ---
def load_data(fname):
    df = pd.read_table(fname, sep='::', header=None, engine='python', names=['u','i','r','t'])
    df = df[df['r'] >= 4] # Ratings >= 4
    user_counts = df.groupby('u').size()
    df = df[df['u'].isin(user_counts[user_counts >= 5].index)] # Min 5 interactions
    
    item_map = {old: i + 1 for i, old in enumerate(df['i'].unique())}
    df['i'] = df['i'].map(item_map)
    df = df.sort_values(by=['u', 't'])
    
    User = defaultdict(list)
    for u, i in zip(df['u'], df['i']):
        User[u].append(i)
    
    itemnum = len(item_map)
    train, val, test = {}, {}, {}
    for u in User:
        train[u] = User[u][:-2]
        val[u] = [User[u][-2]]
        test[u] = [User[u][-1]]
    return train, val, test, itemnum

# --- 3. SASREC ARCHITECTURE ---
class SASRec(nn.Module):
    def __init__(self, item_count, max_len, hidden_units, num_blocks, num_heads, dropout_rate, device):
        super(SASRec, self).__init__()
        self.device = device
        self.item_emb = nn.Embedding(item_count + 1, hidden_units, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, hidden_units)
        self.emb_dropout = nn.Dropout(p=dropout_rate)
        
        self.attention_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=hidden_units, nhead=num_heads, 
                                       dim_feedforward=hidden_units, dropout=dropout_rate,
                                       activation='relu', batch_first=True)
            for _ in range(num_blocks)
        ])
        self.last_layernorm = nn.LayerNorm(hidden_units, eps=1e-8)

    def forward(self, log_seqs):
        seqs = self.item_emb(torch.LongTensor(log_seqs).to(self.device))
        pos = torch.arange(log_seqs.shape[1], device=self.device).unsqueeze(0)
        x = self.emb_dropout(seqs + self.pos_emb(pos))
        
        timeline_mask = torch.BoolTensor(log_seqs == 0).to(self.device)
        sz = log_seqs.shape[1]
        causal_mask = torch.triu(torch.ones(sz, sz), diagonal=1).bool().to(self.device)

        for layer in self.attention_layers:
            x = layer(x, src_mask=causal_mask, src_key_padding_mask=timeline_mask)
        return self.last_layernorm(x)

# --- 4. EVALUATION ---
def evaluate_metrics(model, train_dict, val_dict, test_dict, itemnum, args, mode='test'):
    model.eval()
    eval_set = test_dict if mode == 'test' else val_dict
    Recall10, NDCG10 = 0, 0
    # Evaluate more users for the final report (e.g., 500)
    sample_users = random.sample(list(eval_set.keys()), min(len(eval_set), 500))
    
    for u in sample_users:
        if len(train_dict[u]) < 1: continue
        seq = np.zeros([args.maxlen], dtype=np.int32)
        idx = args.maxlen - 1
        # Build sequence from all previous items
        history = train_dict[u] + (val_dict[u] if mode == 'test' else [])
        for i in reversed(history):
            seq[idx] = i
            idx -= 1
            if idx == -1: break

        item_idx = [eval_set[u][0]] # Pos
        rated = set(train_dict[u] + val_dict[u] + test_dict[u])
        for _ in range(100):
            t = np.random.randint(1, itemnum + 1)
            while t in rated: t = np.random.randint(1, itemnum + 1)
            item_idx.append(t)

        with torch.no_grad():
            # Get representation of the LAST item in sequence
            feat = model(np.array([seq]))[:, -1, :]
            item_embs = model.item_emb(torch.LongTensor(item_idx).to(args.device))
            logits = item_embs.matmul(feat.unsqueeze(-1)).squeeze()
            rank = (-logits).argsort().argsort()[0].item()

        if rank < 10:
            Recall10 += 1
            NDCG10 += 1 / np.log2(rank + 2)
            
    return Recall10 / len(sample_users), NDCG10 / len(sample_users)

# --- 5. FULL TRAINING LOOP ---
train, val, test, itemnum = load_data('ratings.dat')
model = SASRec(itemnum, args.maxlen, args.hidden_units, args.num_blocks, args.num_heads, args.dropout_rate, args.device).to(args.device)
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98))
criterion = torch.nn.BCEWithLogitsLoss()

best_ndcg, patience_cnt = 0, 0
best_model = None

print("Starting Full Sequence Training...")
user_list = list(train.keys())

for epoch in range(1, args.num_epochs + 1):
    model.train()
    random.shuffle(user_list)
    epoch_losses = []
    
    # Iterate through all users in batches
    for i in range(0, len(user_list), args.batch_size):
        batch_users = user_list[i : i + args.batch_size]
        seq_batch, pos_batch, neg_batch = [], [], []
        
        for u in batch_users:
            seq = np.zeros([args.maxlen], dtype=np.int32)
            pos = np.zeros([args.maxlen], dtype=np.int32)
            neg = np.zeros([args.maxlen], dtype=np.int32)
            
            # Use entire sequence for training
            # Input: [s1, s2, s3], Target Pos: [s2, s3, s4], Target Neg: [r, r, r]
            nxt = train[u][-1]
            idx = args.maxlen - 1
            for j in range(len(train[u]) - 2, -1, -1):
                seq[idx] = train[u][j]
                pos[idx] = nxt
                # Sample a negative for every position
                n = np.random.randint(1, itemnum + 1)
                while n in train[u]: n = np.random.randint(1, itemnum + 1)
                neg[idx] = n
                
                nxt = train[u][j]
                idx -= 1
                if idx == -1: break
            
            seq_batch.append(seq); pos_batch.append(pos); neg_batch.append(neg)

        optimizer.zero_grad()
        # Feed entire sequences into Transformer
        output = model(np.array(seq_batch)) # [Batch, Maxlen, Hidden]
        
        pos_emb = model.item_emb(torch.LongTensor(pos_batch).to(args.device))
        neg_emb = model.item_emb(torch.LongTensor(neg_batch).to(args.device))
        
        pos_logits = (output * pos_emb).sum(dim=-1)
        neg_logits = (output * neg_emb).sum(dim=-1)
        
        # Mask out the padding (0s) so they don't affect the loss
        mask = torch.BoolTensor(np.array(pos_batch) != 0).to(args.device)
        loss = criterion(pos_logits[mask], torch.ones_like(pos_logits[mask])) + \
               criterion(neg_logits[mask], torch.zeros_like(neg_logits[mask]))
        
        loss.backward()
        optimizer.step()
        epoch_losses.append(loss.item())

    # Validation & Early Stopping
    r10, n10 = evaluate_metrics(model, train, val, test, itemnum, args, mode='val')
    print(f"Epoch {epoch} | Loss: {np.mean(epoch_losses):.4f} | Val NDCG@10: {n10:.4f}")
    
    if n10 > best_ndcg:
        best_ndcg = n10
        best_model = copy.deepcopy(model.state_dict())
        patience_cnt = 0
    else:
        patience_cnt += 1
    
    if patience_cnt >= args.patience:
        print("Early stopping!")
        break

# Final Result
model.load_state_dict(best_model)
r10, n10 = evaluate_metrics(model, train, val, test, itemnum, args, mode='test')
print(f"\nFINAL TEST RESULT >> Recall@10: {r10:.4f}, NDCG@10: {n10:.4f}")