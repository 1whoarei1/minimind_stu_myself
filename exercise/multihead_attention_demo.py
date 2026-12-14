import torch

from attention import MultiHeadCausalSelfAttention


# Use fixed random weights and inputs so the demonstration is repeatable.
torch.manual_seed(21)

batch_size = 2
sequence_length = 5
hidden_size = 16
num_heads = 4
head_dim = hidden_size // num_heads

# Example input vectors, as if they had come from Token Embedding.
x = torch.randn(batch_size, sequence_length, hidden_size)

attention = MultiHeadCausalSelfAttention(
    hidden_size=hidden_size,
    num_heads=num_heads,
)

output, trace = attention(x, return_debug=True)

print("Input shape:", tuple(x.shape))
print("Hidden size:", hidden_size)
print("Number of heads:", num_heads)
print("Dimension per head:", head_dim)
print()

# The Q/K/V tensors are stored with the head dimension explicit.
for name in ["query_heads", "key_heads", "value_heads"]:
    print(f"{name} shape: {tuple(trace[name].shape)}")

# Looking at one head removes the head axis:
# (B, H, T, head_dim) -> (B, T, head_dim)
print(
    "One head's Query shape:",
    tuple(trace["query_heads"][:, 0, :, :].shape),
)
print()

for name in [
    "scores",
    "future_mask",
    "masked_scores",
    "attention_weights",
    "attended_heads",
    "concatenated",
]:
    value = trace[name]
    print(f"{name} shape: {tuple(value.shape)}")
    print(value)
    print()

print("Final output shape:", tuple(output.shape))

# Check 1: multi-head attention preserves the model hidden shape.
assert output.shape == x.shape

# Check 2: each head's attention weights sum to 1 for every query.
row_sums = trace["attention_weights"].sum(dim=-1)
assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6)

# Check 3: no head can attend to a future token.
expanded_future_mask = trace["future_mask"][None, None, :, :].expand_as(
    trace["attention_weights"]
)
future_weights = trace["attention_weights"].masked_select(
    expanded_future_mask
)
assert torch.count_nonzero(future_weights).item() == 0

# Check 4: concatenating H heads restores the original hidden size.
assert trace["concatenated"].shape == (
    batch_size,
    sequence_length,
    hidden_size,
)

# Check 5: the first position can only attend to itself.
first_position_weights = trace["attention_weights"][:, :, 0, :]
expected_first_position = torch.zeros_like(first_position_weights)
expected_first_position[..., 0] = 1.0
assert torch.allclose(
    first_position_weights,
    expected_first_position,
    atol=1e-6,
)

print()
print("All multi-head attention checks passed.")
