import torch
import numpy as np
import random

def evaluate_model(model, train, val, test, itemnum, maxlen, device, k_list=[10, 20]):
    model.eval()
    results = {f'Recall@{k}': 0.0 for k in k_list}
    results.update({f'NDCG@{k}': 0.0 for k in k_list})
    
    # Sample 100 users for quick evaluation
    sample_users = random.sample(list(test.keys()), min(len(test), 100))
    
    for u in sample_users:
        seq = np.zeros([maxlen], dtype=np.int32)
        idx = maxlen - 1
        for i in reversed(train[u]):
            seq[idx] = i
            idx -= 1
            if idx == -1: break

        item_idx = [test[u][0]] # The positive ground truth
        rated = set(train[u] + val[u] + test[u])
        
        # 100 negative samples
        for _ in range(100):
            t = np.random.randint(1, itemnum + 1)
            while t in rated: t = np.random.randint(1, itemnum + 1)
            item_idx.append(t)

        with torch.no_grad():
            predictions = -model.predict(np.array([seq]), np.array(item_idx))[0]
            rank = predictions.argsort().argsort()[0].item()

        for k in k_list:
            if rank < k:
                results[f'Recall@{k}'] += 1
                results[f'NDCG@{k}'] += 1 / np.log2(rank + 2)

    for key in results: 
        results[key] /= len(sample_users)
    return results