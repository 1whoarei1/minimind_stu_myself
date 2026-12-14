import torch
from torch import nn

from rmsnorm import RMSNorm


torch.set_printoptions(precision=4, sci_mode=False)
torch.manual_seed(11)

batch_size = 2
sequence_length = 3
hidden_size = 4

# Each token has a 4-dimensional vector.
x = torch.tensor(
    [
        [
            [3.0, 4.0, 0.0, 0.0],
            [1.0, 2.0, 2.0, 1.0],
            [10.0, 0.0, 0.0, 0.0],
        ],
        [
            [0.5, 1.0, 1.5, 2.0],
            [-3.0, 1.0, 2.0, -2.0],
            [2.0, 2.0, 2.0, 2.0],
        ],
    ],
    dtype=torch.float32,
)

norm = RMSNorm(hidden_size)
# Keep gamma equal to one so we can inspect the normalization itself.
with torch.no_grad():
    norm.weight.fill_(1.0)

normalized = norm(x)
rms_after_norm = normalized.pow(2).mean(dim=-1).sqrt()

print("--- RMSNorm ---")
print("Input shape:", tuple(x.shape))
print("Input:", x)
print("Normalized shape:", tuple(normalized.shape))
print("Normalized:", normalized)
print("RMS of each token after normalization:")
print(rms_after_norm)

# Check that RMSNorm preserves shape and produces RMS close to 1.
assert normalized.shape == x.shape
assert torch.allclose(
    rms_after_norm,
    torch.ones_like(rms_after_norm),
    atol=1e-5,
)
print("RMSNorm checks passed.")

# This is a teaching skeleton for the Pre-Norm residual pattern.
# The Linear layers stand in for Attention and FFN; they are not those modules.
attention_stand_in = nn.Linear(hidden_size, hidden_size, bias=False)
ffn_stand_in = nn.Linear(hidden_size, hidden_size, bias=False)

# First sublayer: x = x + Attention(RMSNorm(x))
residual_1 = x
attention_input = norm(x)
attention_output = attention_stand_in(attention_input)
x_after_attention = residual_1 + attention_output

# Second sublayer: x = x + FFN(RMSNorm(x))
residual_2 = x_after_attention
ffn_input = norm(x_after_attention)
ffn_output = ffn_stand_in(ffn_input)
block_output = residual_2 + ffn_output

print("\n--- Pre-Norm residual pattern ---")
print("Original x shape:", tuple(x.shape))
print("Attention input shape:", tuple(attention_input.shape))
print("Attention output shape:", tuple(attention_output.shape))
print("After first residual shape:", tuple(x_after_attention.shape))
print("FFN input shape:", tuple(ffn_input.shape))
print("FFN output shape:", tuple(ffn_output.shape))
print("After second residual shape:", tuple(block_output.shape))

# Residual addition preserves the original shape.
assert attention_output.shape == residual_1.shape
assert x_after_attention.shape == x.shape
assert ffn_output.shape == residual_2.shape
assert block_output.shape == x.shape

# The identity path is explicit: output = input + sublayer(input).
# Subtracting the sublayer result recovers the residual input.
assert torch.allclose(
    x_after_attention - attention_output,
    residual_1,
    atol=1e-6,
)
assert torch.allclose(
    block_output - ffn_output,
    residual_2,
    atol=1e-6,
)

# Demonstrate the direct identity gradient path:
# if the sublayer branch is zero, d(output)/d(input) is exactly 1.
identity_input = torch.randn(4, requires_grad=True)
zero_branch = identity_input * 0.0
identity_output = identity_input + zero_branch
identity_output.sum().backward()
assert torch.allclose(identity_input.grad, torch.ones_like(identity_input))

print("Residual connection checks passed.")
print("Identity-path gradient:", identity_input.grad)
