import torch
from torch import nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization over the last dimension."""

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()

        self.eps = eps

        # One learnable scale value for each hidden dimension.
        # There is no bias term in this RMSNorm implementation.
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x):
        # Calculate the mean of squared values for each token vector.
        mean_square = x.pow(2).mean(dim=-1, keepdim=True)

        # rsqrt(z) means 1 / sqrt(z).
        # The result has the same leading dimensions as x, with last dim = 1.
        inverse_rms = torch.rsqrt(mean_square + self.eps)

        # Normalize each token vector, then apply the learnable scale.
        normalized = x * inverse_rms
        output = normalized * self.weight

        return output
