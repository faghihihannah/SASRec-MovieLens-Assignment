import torch
import torch.nn as nn
import numpy as np

class SASRec(nn.Module):
    def __init__(self, item_count, max_len, hidden_units, num_blocks, num_heads, dropout_rate, device):
        super(SASRec, self).__init__()
        self.device = device
        
        # Embeddings
        self.item_emb = nn.Embedding(item_count + 1, hidden_units, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, hidden_units)
        self.emb_dropout = nn.Dropout(p=dropout_rate)

        # Transformer Blocks
        self.attention_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_units, 
                nhead=num_heads, 
                dim_feedforward=hidden_units, 
                dropout=dropout_rate,
                activation='relu', 
                batch_first=True
            ) for _ in range(num_blocks)
        ])
        
        self.last_layernorm = nn.LayerNorm(hidden_units, eps=1e-8)

    def forward(self, log_seqs):
        # Convert input to tensor
        seqs = self.item_emb(torch.LongTensor(log_seqs).to(self.device))
        
        # Positional Encoding
        pos = torch.arange(log_seqs.shape[1], device=self.device).unsqueeze(0)
        x = self.emb_dropout(seqs + self.pos_emb(pos))
        
        # Masks
        timeline_mask = torch.BoolTensor(log_seqs == 0).to(self.device)
        sz = log_seqs.shape[1]
        causal_mask = torch.triu(torch.ones(sz, sz), diagonal=1).bool().to(self.device)

        for layer in self.attention_layers:
            x = layer(x, src_mask=causal_mask, src_key_padding_mask=timeline_mask)
            
        return self.last_layernorm(x)

    def predict(self, log_seqs, item_indices):
        final_feat = self.forward(log_seqs)[:, -1, :] # Last item representation
        item_embs = self.item_emb(torch.LongTensor(item_indices).to(self.device))
        return item_embs.matmul(final_feat.unsqueeze(-1)).squeeze(-1)