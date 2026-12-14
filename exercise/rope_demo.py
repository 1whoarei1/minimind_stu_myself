import torch

from rope import apply_rope


torch.set_printoptions(precision=4, sci_mode=False)

# Three identical token vectors; only their positions differ.
q = torch.tensor([[[[1.0, 0.0, 1.0, 0.0]] * 3]])
k = q.clone()
positions = torch.arange(3)

rotated_q = apply_rope(q, positions)
rotated_k = apply_rope(k, positions)

scores_before = q @ k.transpose(-2, -1)
scores_after = rotated_q @ rotated_k.transpose(-2, -1)

print("Positions:", positions)
print("Original Q:", q)
print("Rotated Q:", rotated_q)
print("Shape before:", tuple(q.shape))
print("Shape after:", tuple(rotated_q.shape))
print("QK^T before RoPE:", scores_before[0, 0])
print("QK^T after RoPE:", scores_after[0, 0])

# Shifting every position by the same amount preserves relative distances.
shifted_q = apply_rope(q, positions + 5)
shifted_k = apply_rope(k, positions + 5)
shifted_scores = shifted_q @ shifted_k.transpose(-2, -1)

assert rotated_q.shape == q.shape
assert torch.allclose(q.norm(dim=-1), rotated_q.norm(dim=-1), atol=1e-6)
assert torch.allclose(scores_before.diagonal(dim1=-2, dim2=-1),
                      scores_after.diagonal(dim1=-2, dim2=-1), atol=1e-6)
assert torch.allclose(scores_after, shifted_scores, atol=1e-6)
assert not torch.allclose(scores_before, scores_after)

# Check compatibility with the previous multi-head example.
x = torch.randn(2, 4, 5, 4)
assert apply_rope(x, torch.arange(5)).shape == x.shape

print("All RoPE checks passed.")
