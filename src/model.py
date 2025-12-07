import torch
import torch.nn as nn

class TransformerQRDQN(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_heads, n_layers, quantiles=32):
        super().__init__()
        self.quantiles = quantiles
        self.embedding = nn.Linear(input_dim, hidden_dim)

        layer = nn.TransformerEncoderLayer(hidden_dim, n_heads, dim_feedforward=hidden_dim*4)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)

        self.head = nn.Linear(hidden_dim, quantiles * 2)  # 2 actions: FLAT, LONG

    def forward(self, x):
        x = self.embedding(x)
        x = self.encoder(x)
        x = x.mean(dim=1)
        q = self.head(x)
        return q.view(-1, 2, self.quantiles)
