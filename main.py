import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import random
import os
import copy
from collections import defaultdict

# --- 1. CONFIGURATION & HYPERPARAMETERS ---
class Args:
    # Model Architecture
    maxlen = 50          # Max sequence length
    hidden_units = 50    # Dimensions of embeddings
    num_blocks = 4       # Number of Transformer layers
    num_heads = 1        # Number of attention heads
    dropout_rate = 0.2
    
    # Training Setup
    batch_size = 128
    lr = 0.001
    num_epochs = 100     # Maximum epochs
    patience = 5         # Early stopping: stop if no improvement for 5 evaluations
    
    device = 'cpu'       # Use 'cpu' for Mac compatibility

args = Args()

# --- 2. DATA PREPROCESSING (15 Points) ---
def load_data(fname):
    print("Step 1: Loading and filtering data...")
    # Load MovieLens 1M
    df = pd.read_table(fname, sep='::', header=None, engine='python', names=['u','i','r','t'])
    
    # Filter: Ratings >= 4 are positive
    df = df[df['r'] >= 4]
    
    # Filter: Users with at least 5 interactions
    user_counts = df.groupby('u').size()
    df = df[df['u'].isin(user_counts[user_counts >= 5].index)]
    
    # Map item IDs to 1...N
    item_map = {old: i + 1 for i, old in enumerate(df['i'].unique())}
    df['i'] = df['i'].map(item_map)
    
    # Sort by user and timestamp
    df = df.sort_values(by=['u', 't'])
    
    User = defaultdict(list)
    for u, i in zip(df['u'], df['i']):
        User[u].append(i)
    
    usernum = df['u'].max()
    itemnum = len(item_map)
    
    # Leave-one-out split
    train, val, test = {}, {}, {}
    for u in User:
        train[u] = User[u][:-2] # All but last two
        val[u] = [User[u][-2]]  # Second to last
        test[u] = [User[u][-1]] # Last item
        
    return train, val, test, usernum, itemnum

# --- 3. SASREC MODEL ARCHITECTURE (20 Points) ---
class SASRec(nn.Module):
    def __init__(self, item_count, max_len, hidden_units, num_blocks, num_heads, dropout_rate, device):
        super(SASRec, self).__init__()
        self.device = device
        
        # Item and Positional Embeddings
        self.item_emb = nn.Embedding(item_count + 1, hidden_units, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, hidden_units)
        self.emb_dropout = nn.Dropout(p=dropout_rate)

        # Transformer Blocks
        self.attention_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_units, nhead=num_heads, 
                dim_feedforward=hidden_units, dropout=dropout_rate,
                activation='relu', batch_first=True
            ) for _ in range(num_blocks)
        ])
        
        self.last_layernorm = nn.LayerNorm(hidden_units, eps=1e-8)

    def forward(self, log_seqs):
        # Create input embeddings
        seqs = self.item_emb(torch.LongTensor(log_seqs).to(self.device))
        
        # Add Positional Encoding
        pos = torch.arange(log_seqs.shape[1], device=self.device).unsqueeze(0)
        x = self.emb_dropout(seqs + self.pos_emb(pos))
        
        # Padding Mask (ignore zeros) and Causal Mask (ignore future)
        timeline_mask = torch.BoolTensor(log_seqs == 0).to(self.device)
        sz = log_seqs.shape[1]
        causal_mask = torch.triu(torch.ones(sz, sz), diagonal=1).bool().to(self.device)

        for layer in self.attention_layers:
            x = layer(x, src_mask=causal_mask, src_key_padding_mask=timeline_mask)
            
        return self.last_layernorm(x)

    def predict(self, log_seqs, item_indices):
        # Get the hidden state of the last item in the sequence
        final_feat = self.forward(log_seqs)[:, -1, :]
        item_embs = self.item_emb(torch.LongTensor(item_indices).to(self.device))
        # Matrix multiplication to get scores for candidates
        return item_embs.matmul(final_feat.unsqueeze(-1)).squeeze(-1)

# --- 4. EVALUATION UTILITY (15 Points) ---
def evaluate_model(model, train_set, val_set, eval_dict, itemnum, args):
    model.eval()
    k_list = [10, 20]
    results = {f'Recall@{k}': 0.0 for k in k_list}
    results.update({f'NDCG@{k}': 0.0 for k in k_list})
    
    # Sample a portion of users for evaluation speed
    users = list(eval_dict.keys())
    sample_size = min(len(users), 100)
    sample_users = random.sample(users, sample_size)
    
    for u in sample_users:
        # Prepare input sequence (padding to maxlen)
        seq = np.zeros([args.maxlen], dtype=np.int32)
        idx = args.maxlen - 1
        for i in reversed(train_set[u]):
            seq[idx] = i
            idx -= 1
            if idx == -1: break

        # Evaluation candidates: 1 Positive + 100 Random Negatives
        ground_truth = eval_dict[u][0]
        item_idx = [ground_truth]
        rated = set(train_set[u] + val_set[u]) # Items the user already saw
        
        for _ in range(100):
            t = np.random.randint(1, itemnum + 1)
            while t in rated: t = np.random.randint(1, itemnum + 1)
            item_idx.append(t)

        with torch.no_grad():
            predictions = -model.predict(np.array([seq]), np.array(item_idx))[0]
            rank = predictions.argsort().argsort()[0].item() # Rank of ground truth

        for k in k_list:
            if rank < k:
                results[f'Recall@{k}'] += 1
                results[f'NDCG@{k}'] += 1 / np.log2(rank + 2)

    for key in results: 
        results[key] /= sample_size
    return results

# --- 5. TRAINING AND OPTIMIZATION (20 Points) ---
if __name__ == "__main__":
    print("--- STARTING SASREC PROJECT ---")
    train, val, test, usernum, itemnum = load_data('ratings.dat')
    print(f"Dataset Ready: {usernum} Users | {itemnum} Items")

    model = SASRec(itemnum, args.maxlen, args.hidden_units, 
                   args.num_blocks, args.num_heads, args.dropout_rate, args.device).to(args.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.BCEWithLogitsLoss()

    best_ndcg = 0
    best_weights = None
    patience_cnt = 0

    print("\nStarting Training with Early Stopping...")
    for epoch in range(1, args.num_epochs + 1):
        model.train()
        
        # Batch Sampling with Negative Sampling
        user_ids = random.sample(list(train.keys()), args.batch_size)
        s_list, p_list, n_list = [], [], []
        for u in user_ids:
            seq = np.zeros([args.maxlen], dtype=np.int32)
            idx = args.maxlen - 1
            for i in reversed(train[u][:-1]): # Leave last training item for target
                seq[idx] = i
                idx -= 1
                if idx == -1: break
            s_list.append(seq)
            p_list.append(train[u][-1]) # Positive target
            
            neg = np.random.randint(1, itemnum + 1)
            while neg in train[u]: neg = np.random.randint(1, itemnum + 1)
            n_list.append(neg) # Negative target

        optimizer.zero_grad()
        logits = model(np.array(s_list))[:, -1, :] # Last position output
        pos_emb = model.item_emb(torch.LongTensor(p_list).to(args.device))
        neg_emb = model.item_emb(torch.LongTensor(n_list).to(args.device))
        
        pos_score = (logits * pos_emb).sum(-1)
        neg_score = (logits * neg_emb).sum(-1)
        
        # BCE Loss (Positives = 1, Negatives = 0)
        loss = criterion(pos_score, torch.ones(args.batch_size).to(args.device)) + \
               criterion(neg_score, torch.zeros(args.batch_size).to(args.device))
        
        loss.backward()
        optimizer.step()

        # Validation for Early Stopping
        if epoch % 1 == 0:
            val_metrics = evaluate_model(model, train, val, val, itemnum, args)
            curr_ndcg = val_metrics['NDCG@10']
            print(f"Epoch {epoch:03d} | Loss: {loss.item():.4f} | Val NDCG@10: {curr_ndcg:.4f}")
            
            if curr_ndcg > best_ndcg:
                best_ndcg = curr_ndcg
                best_weights = copy.deepcopy(model.state_dict())
                patience_cnt = 0
                print("   ✨ New Best Performance!")
            else:
                patience_cnt += 1
            
            if patience_cnt >= args.patience:
                print(f"\n🛑 Early Stopping! No improvement for {args.patience} epochs.")
                break

    # --- 6. FINAL EVALUATION & SAVING ---
    print("\n--- FINAL TEST RESULTS ---")
    model.load_state_dict(best_weights) # Load the best model
    test_metrics = evaluate_model(model, train, val, test, itemnum, args)
    
    # Save Model Weights
    torch.save(best_weights, "sasrec_best_model.pth")
    
    # Save Results to File
    with open("experiment_results.txt", "a") as f:
        f.write(f"\nConfig: Hidden={args.hidden_units}, Blocks={args.num_blocks}\n")
        for k, v in test_metrics.items():
            print(f"{k}: {v:.4f}")
            f.write(f"{k}: {v:.4f}\n")
    
    print("\n✅ Results saved to experiment_results.txt")
    print("✅ Best model weights saved to sasrec_best_model.pth")