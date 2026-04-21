import torch
import numpy as np
import random
from model import SASRec
from data_utils import load_data
from train_eval import evaluate_model

# --- SETTINGS ---
class Args:
    maxlen = 50
    hidden_units = 50
    num_blocks = 2
    num_heads = 1
    dropout_rate = 0.2
    batch_size = 128
    lr = 0.001
    num_epochs = 20
    device = 'cpu'

args = Args()

# --- EXECUTION ---
train, val, test, usernum, itemnum = load_data('ratings.dat', args.maxlen)
print(f"Data ready: {usernum} users, {itemnum} items.")

model = SASRec(itemnum, args.maxlen, args.hidden_units, 
               args.num_blocks, args.num_heads, args.dropout_rate, args.device).to(args.device)

optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
criterion = torch.nn.BCEWithLogitsLoss()

print("\nStarting Training...")
for epoch in range(1, args.num_epochs + 1):
    model.train()
    
    # Simple Batch Sampling
    user_ids = random.sample(list(train.keys()), args.batch_size)
    s_list, p_list, n_list = [], [], []
    for u in user_ids:
        seq = np.zeros([args.maxlen], dtype=np.int32)
        idx = args.maxlen - 1
        for i in reversed(train[u][:-1]):
            seq[idx] = i
            idx -= 1
            if idx == -1: break
        s_list.append(seq)
        p_list.append(train[u][-1])
        neg = np.random.randint(1, itemnum + 1)
        while neg in train[u]: neg = np.random.randint(1, itemnum + 1)
        n_list.append(neg)

    optimizer.zero_grad()
    logits = model(np.array(s_list))[:, -1, :]
    pos_emb = model.item_emb(torch.LongTensor(p_list).to(args.device))
    neg_emb = model.item_emb(torch.LongTensor(n_list).to(args.device))
    
    loss = criterion((logits * pos_emb).sum(-1), torch.ones(args.batch_size).to(args.device)) + \
           criterion((logits * neg_emb).sum(-1), torch.zeros(args.batch_size).to(args.device))
    
    loss.backward()
    optimizer.step()

    if epoch % 5 == 0 or epoch == 1:
        metrics = evaluate_model(model, train, val, test, itemnum, args.maxlen, args.device)
        print(f"Epoch {epoch} | Loss: {loss.item():.4f} | R@10: {metrics['Recall@10']:.4f}")

print("\n--- FINAL TEST SET EVALUATION ---")
final_metrics = evaluate_model(model, train, val, test, itemnum, args.maxlen, args.device)
for k, v in final_metrics.items():
    print(f"{k}: {v:.4f}")