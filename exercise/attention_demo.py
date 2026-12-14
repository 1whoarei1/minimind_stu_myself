import torch

from attention import CausalSelfAttention


# Make the random projection weights repeatable for this demonstration.
torch.manual_seed(7)

batch_size = 2
sequence_length = 3
hidden_size = 4

# In a real model, x would usually come from Token Embedding or a previous block.
# Here we provide small, easy-to-inspect vectors directly.
x = torch.tensor(
    [
        [
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 0.0],
        ],
        [
            [0.5, 0.5, 0.0, 0.0],
            [0.0, 0.5, 0.5, 0.0],
            [0.0, 0.0, 0.5, 0.5],
        ],
    ],
    dtype=torch.float32,
)

attention = CausalSelfAttention(hidden_size)

# Ask for the debug trace so we can inspect intermediate values.
output, trace = attention(x, return_debug=True)

print("Input shape:", tuple(x.shape))
print()

for name in [
    "query",
    "key",
    "value",
    "scores",
    "future_mask",
    "masked_scores",
    "attention_weights",
    "attended",
]:
    value = trace[name]
    print(f"{name} shape: {tuple(value.shape)}")
    print(value)
    print()

print("Final output shape:", tuple(output.shape))
print(output)

# Check 1: attention output keeps (B, T, D).
assert output.shape == x.shape

# Check 2: every query's attention weights sum to 1.
row_sums = trace["attention_weights"].sum(dim=-1)
expected_sums = torch.ones_like(row_sums)
assert torch.allclose(row_sums, expected_sums, atol=1e-6)

# Check 3: attention never assigns weight to a future token.
future_weights = trace["attention_weights"].masked_select(
    trace["future_mask"].unsqueeze(0)
)
assert torch.count_nonzero(future_weights).item() == 0

# At position 0, only position 0 is visible.
assert torch.allclose(
    trace["attention_weights"][:, 0, :],
    torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    atol=1e-6,
)

print()
print("All attention checks passed.")
