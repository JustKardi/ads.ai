import torch
import torch.nn as nn

class TinyAdTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=4, num_layers=16, dim_feedforward=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = nn.Parameter(torch.zeros(1, 512, d_model))  # max len 512
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, src):
        # src shape: [seq_len, batch]
        seq_len, batch_size = src.shape
        emb = self.embedding(src)  # [seq_len, batch, d_model]
        # Positional encoding: [seq_len, 1, d_model] so it broadcasts over batch
        pos = self.pos_encoder[:, :seq_len, :].permute(1, 0, 2)  # [seq_len, 1, d_model]
        emb = emb + pos  # broadcast along batch dimension

        out = self.transformer(emb)  # [seq_len, batch, d_model]
        return self.fc_out(out)       # [seq_len, batch, vocab_size]

