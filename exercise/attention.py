import math

import torch
from torch import nn

from rope import apply_rope


class CausalSelfAttention(nn.Module):
    """A small, single-head causal self-attention layer for learning."""

    def __init__(self, hidden_size):
        super().__init__()

        # Each projection maps a token vector to its Query, Key or Value.
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        # Mix the attended result once more before returning it.
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x, return_debug=False):
        # x shape: (batch_size, sequence_length, hidden_size)
        batch_size, sequence_length, hidden_size = x.shape

        # 1. Create Q, K and V: each has shape (B, T, D).
        query = self.q_proj(x)
        key = self.k_proj(x)
        value = self.v_proj(x)

        # 2. Compare every Query with every Key.
        # (B, T, D) @ (B, D, T) -> (B, T, T)
        scores = query @ key.transpose(-2, -1)

        # 3. Scale the scores to keep their magnitude manageable.
        scores = scores / math.sqrt(hidden_size)

        # 4. Build a causal mask.
        # True means this query position must not look at that future key.
        future_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=x.device,
            ),
            diagonal=1,
        )

        # Replace forbidden future scores with negative infinity.
        masked_scores = scores.masked_fill(future_mask, float("-inf"))

        # 5. Turn scores into weights. Each query row sums to 1.
        attention_weights = torch.softmax(masked_scores, dim=-1)

        # 6. Mix the Value vectors using the attention weights.
        # (B, T, T) @ (B, T, D) -> (B, T, D)
        attended = attention_weights @ value

        # 7. Output projection keeps the hidden size unchanged.
        output = self.o_proj(attended)

        if return_debug:
            trace = {
                "query": query,
                "key": key,
                "value": value,
                "scores": scores,
                "future_mask": future_mask,
                "masked_scores": masked_scores,
                "attention_weights": attention_weights,
                "attended": attended,
            }
            return output, trace

        return output



class MultiHeadCausalSelfAttention(nn.Module):
    """A beginner-friendly multi-head causal self-attention layer."""

    def __init__(self, hidden_size, num_heads, use_rope=False):
        super().__init__()

        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.use_rope = use_rope

        # These projections first create full-size Q, K and V tensors.
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        # After the heads are concatenated, mix them with an output projection.
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x, return_debug=False):
        # x shape: (B, T, D)
        batch_size, sequence_length, hidden_size = x.shape

        # 1. Project each token into full-size Q, K and V.
        # Each projected tensor has shape (B, T, D).
        query = self.q_proj(x)
        key = self.k_proj(x)
        value = self.v_proj(x)

        # 2. Split the final D dimension into H heads of head_dim.
        # (B, T, D) -> (B, T, H, head_dim)
        query = query.reshape(
            batch_size, sequence_length, self.num_heads, self.head_dim
        )
        key = key.reshape(
            batch_size, sequence_length, self.num_heads, self.head_dim
        )
        value = value.reshape(
            batch_size, sequence_length, self.num_heads, self.head_dim
        )

        # 3. Move the head dimension before the sequence dimension.
        # (B, T, H, head_dim) -> (B, H, T, head_dim)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        # Keep the projected Q and K so the demo can compare before/after RoPE.
        query_before_rope = query
        key_before_rope = key

        # 4. Apply positional rotation to Q and K, but never to V.
        if self.use_rope:
            positions = torch.arange(sequence_length, device=x.device)
            query = apply_rope(query, positions)
            key = apply_rope(key, positions)

        # 5. Each head computes its own QK^T attention scores.
        # (B, H, T, head_dim) @ (B, H, head_dim, T)
        # -> (B, H, T, T)
        scores = query @ key.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)

        # 5. Create one causal mask shared by every batch and every head.
        future_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=x.device,
            ),
            diagonal=1,
        )

        # Add two leading dimensions so the (T, T) mask broadcasts to (B, H, T, T).
        masked_scores = scores.masked_fill(
            future_mask[None, None, :, :],
            float("-inf"),
        )

        # 6. Normalize each query's scores across the key positions.
        attention_weights = torch.softmax(masked_scores, dim=-1)

        # 7. Each head mixes its own Value vectors.
        # (B, H, T, T) @ (B, H, T, head_dim)
        # -> (B, H, T, head_dim)
        attended_heads = attention_weights @ value

        # 8. Put sequence before heads, then join H * head_dim back into D.
        # (B, H, T, head_dim) -> (B, T, H, head_dim) -> (B, T, D)
        concatenated = (
            attended_heads.transpose(1, 2)
            .contiguous()
            .view(batch_size, sequence_length, hidden_size)
        )

        # 9. Mix the concatenated head outputs.
        output = self.o_proj(concatenated)

        if return_debug:
            trace = {
                "query_heads_before_rope": query_before_rope,
                "key_heads_before_rope": key_before_rope,
                "query_heads": query,
                "key_heads": key,
                "value_heads": value,
                "scores": scores,
                "future_mask": future_mask,
                "masked_scores": masked_scores,
                "attention_weights": attention_weights,
                "attended_heads": attended_heads,
                "concatenated": concatenated,
            }
            return output, trace

        return output
