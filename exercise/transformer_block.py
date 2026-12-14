import torch
from torch import nn

from attention import MultiHeadCausalSelfAttention
from rmsnorm import RMSNorm


class FeedForward(nn.Module):
    """A simple position-wise FFN: hidden -> wider -> hidden."""

    def __init__(self, hidden_size, ffn_size):
        super().__init__()

        self.up_proj = nn.Linear(hidden_size, ffn_size)
        self.activation = nn.GELU()
        self.down_proj = nn.Linear(ffn_size, hidden_size)

    def forward(self, x, return_debug=False):
        # Each token vector is expanded independently.
        up = self.up_proj(x)

        # GELU adds non-linearity.
        activated = self.activation(up)

        # Project back to hidden_size so the residual addition is possible.
        output = self.down_proj(activated)

        if return_debug:
            trace = {
                "up": up,
                "activated": activated,
            }
            return output, trace

        return output


class TransformerBlock(nn.Module):
    """One Pre-Norm Transformer block for our MiniMind learning project."""

    def __init__(self, hidden_size, num_heads, ffn_size, use_rope=True):
        super().__init__()

        self.attn_norm = RMSNorm(hidden_size)

        self.attention = MultiHeadCausalSelfAttention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            use_rope=use_rope,
        )

        self.ffn_norm = RMSNorm(hidden_size)
        self.ffn = FeedForward(hidden_size, ffn_size)

    def forward(self, x, return_debug=False):
        # First sublayer:
        # normalize x -> attention -> add the original x (residual path).
        attention_input = self.attn_norm(x)

        if return_debug:
            attention_output, attention_trace = self.attention(
                attention_input,
                return_debug=True,
            )
        else:
            attention_output = self.attention(attention_input)
            attention_trace = None

        after_attention = x + attention_output

        # Second sublayer:
        # normalize the updated state -> FFN -> add that state (new residual path).
        ffn_input = self.ffn_norm(after_attention)

        if return_debug:
            ffn_output, ffn_trace = self.ffn(
                ffn_input,
                return_debug=True,
            )
        else:
            ffn_output = self.ffn(ffn_input)
            ffn_trace = None

        output = after_attention + ffn_output

        if return_debug:
            trace = {
                "input": x,
                "attention_input": attention_input,
                "attention_trace": attention_trace,
                "attention_output": attention_output,
                "after_attention_residual": after_attention,
                "ffn_input": ffn_input,
                "ffn_trace": ffn_trace,
                "ffn_output": ffn_output,
                "output": output,
            }
            return output, trace

        return output
