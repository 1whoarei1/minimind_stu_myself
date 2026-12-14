import torch

from transformer_block import TransformerBlock


torch.set_printoptions(precision=4, sci_mode=False)
torch.manual_seed(123)

batch_size = 2
sequence_length = 5
hidden_size = 16
num_heads = 4
ffn_size = 64

# In the full model, this would be the output of Token Embedding
# or the previous Transformer Block.
x = torch.randn(batch_size, sequence_length, hidden_size)

block = TransformerBlock(
    hidden_size=hidden_size,
    num_heads=num_heads,
    ffn_size=ffn_size,
    use_rope=True,
)

output, trace = block(x, return_debug=True)

print("--- TransformerBlock forward pass ---")
for name in [
    "input",
    "attention_input",
    "attention_output",
    "after_attention_residual",
    "ffn_input",
    "ffn_output",
    "output",
]:
    tensor = trace[name]
    print(f"{name:30s} shape = {tuple(tensor.shape)}")

attention_trace = trace["attention_trace"]
print()
print("Q after RoPE:", tuple(attention_trace["query_heads"].shape))
print("K after RoPE:", tuple(attention_trace["key_heads"].shape))
print("V (not rotated):", tuple(attention_trace["value_heads"].shape))
print("Attention weights:", tuple(attention_trace["attention_weights"].shape))
print("FFN expanded hidden:", tuple(trace["ffn_trace"]["up"].shape))

# The block must preserve the input shape so blocks can be stacked.
assert output.shape == x.shape

# Causal attention: all rows sum to one and future positions get zero weight.
weights = attention_trace["attention_weights"]
assert torch.allclose(
    weights.sum(dim=-1),
    torch.ones_like(weights.sum(dim=-1)),
    atol=1e-6,
)

future_mask = attention_trace["future_mask"][None, None, :, :].expand_as(weights)
future_weights = weights.masked_select(future_mask)
assert torch.count_nonzero(future_weights).item() == 0

# Run a tiny backward pass to verify gradients reach every trainable parameter.
loss = output.pow(2).mean()
loss.backward()

missing_gradients = [
    name
    for name, parameter in block.named_parameters()
    if parameter.grad is None
]
non_finite_gradients = [
    name
    for name, parameter in block.named_parameters()
    if parameter.grad is not None
    and not torch.isfinite(parameter.grad).all()
]

print()
print("Demo loss:", loss.item())
print("Trainable parameter count:", sum(p.numel() for p in block.parameters()))
print("Parameters without gradients:", missing_gradients)
print("Parameters with non-finite gradients:", non_finite_gradients)

assert not missing_gradients
assert not non_finite_gradients

print("All TransformerBlock checks passed.")
