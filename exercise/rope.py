import torch


def apply_rope(x, positions, base=10000.0):
    """Rotate adjacent feature pairs using their token positions.

    x: (batch_size, num_heads, sequence_length, head_dim)
    positions: (sequence_length,)
    """
    head_dim = x.shape[-1]
    if head_dim % 2 != 0:
        raise ValueError("RoPE needs an even head_dim.")

    # For d=4, these frequencies are [1.0, 0.01].
    pair_indices = torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32)
    frequencies = 1.0 / (base ** (pair_indices / head_dim))

    # Each token position gets one angle per feature pair: (T, d/2).
    positions = positions.to(device=x.device, dtype=torch.float32)
    angles = positions[:, None] * frequencies[None, :]
    cos = angles.cos().to(x.dtype)[None, None, :, :]
    sin = angles.sin().to(x.dtype)[None, None, :, :]

    # Pair adjacent dimensions: (x0, x1), (x2, x3), ...
    even = x[..., 0::2]
    odd = x[..., 1::2]

    # Rotate each pair using the ordinary 2D rotation formula.
    rotated_even = even * cos - odd * sin
    rotated_odd = even * sin + odd * cos

    # Interleave the two results to recover (B, H, T, d).
    return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)
