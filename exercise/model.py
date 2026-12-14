import torch
from torch import nn


class TinyModel(nn.Module):

    def __init__(self, vocab_size, hidden_size):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, hidden_size
        )

        self.lm_head = nn.Linear(
            hidden_size, vocab_size
        )

    def forward(self, X):
        hidden = self.embedding(X)
        logits = self.lm_head(hidden)
        return logits