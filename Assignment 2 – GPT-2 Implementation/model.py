# model.py
"""
------------------------------------------------------------------
Implementation of the GPT-2 Small (124M) architecture in PyTorch.

This file defines the full Transformer decoder stack used by GPT-2,
including multi-head causal self-attention, feed-forward networks,
layer normalization, and token/positional embeddings.

The model receives a batch of token indices of shape (B, T) and
outputs unnormalized logits of shape (B, T, vocab_size), which can
be used for next-token prediction or text generation.
------------------------------------------------------------------
"""
import math
import torch
import torch.nn as nn

# GPT-2 small / 124M (OpenAI)
GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,  
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": True,  
}


# Layer Normalization over the last dimension.
# Normalizes each embedding vector and applies
# learnable scale and shift parameters.
   
class LayerNorm(nn.Module):
    def __init__(self, emb_dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

# input: (B, T, C)
# Normalize and apply affine transformation
# mean=0 , var=1
    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * x_hat + self.shift

# GELU activation (approximation)
class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))))

# Multi-head causal self-attention layer.
# Each token can only attend to itself and
# to previous tokens in the sequence.
   
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, drop_rate, num_heads, qkv_bias=True):
        super().__init__()
        # Output dimension must be divisible by the number of heads
        assert d_out % num_heads == 0
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        
        # Linear projections for queries, keys and values
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        
        # Final projection after concatenating heads
        self.out_proj = nn.Linear(d_out, d_out, bias=True)
        self.dropout = nn.Dropout(drop_rate)

        # Causal mask to prevent attending to future positions
        # Stored as buffer
        mask = torch.tril(torch.ones(context_length, context_length)).view(1, 1, context_length, context_length)
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        # input: (B, T, C)
        B, T, C = x.shape
         # Compute Q, K, V projections
        q = self.W_query(x)  # (B,T,d_out)
        k = self.W_key(x)
        v = self.W_value(x)

        # split into multiple heads, (B, T, d_out) -> (B, nh, T, head_dim)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

          # Attention scores: QK^T / sqrt(d_k)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

         # Apply causal mask
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        # Softmax over key dimension
        att = torch.softmax(att, dim=-1)
        att = self.dropout(att)

        # weighted sum: (B, nh, T, hd)
        out = att @ v

        # Merge heads back together
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_out)
        out = self.out_proj(out)
        out = self.dropout(out)
        return out

# Feed-Forward Network (MLP)
# GPT-2 uses 4x hidden dim in MLP
# GPT-2 MLP block:
# Linear --> GELU --> Linear --> Dropout
# The hidden dimension is expanded by a factor of 4

class FeedForward(nn.Module):
    def __init__(self, emb_dim, drop_rate):
        super().__init__()
   
        self.layers = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            GELU(),
            nn.Linear(4 * emb_dim, emb_dim),
            nn.Dropout(drop_rate),
        )

    def forward(self, x):
        return self.layers(x)

"""
---------------------------------------------------------
# Single Transformer block using pre-layer normalization:
# LN --> Attention --> Residual
# LN --> FeedForward --> Residual
---------------------------------------------------------
"""
class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            drop_rate=cfg["drop_rate"],
            num_heads=cfg["n_heads"],
            qkv_bias=cfg["qkv_bias"],
        )
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.ff = FeedForward(cfg["emb_dim"], cfg["drop_rate"])

    def forward(self, x):
        x = x + self.att(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x

# GPT-2 Model
"""
--------------------------------------------
Full GPT-2 architecture:
token embeddings + positional embeddings,
stacked Transformer blocks,
final LayerNorm,
logits.
--------------------------------------------
"""
class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        # Output projection to vocabulary size
        # (gives us logits for each token)
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

        # weight tying (GPT-2)
        self.out_head.weight = self.tok_emb.weight

    def forward(self, idx):
        # idx: (B, T)
        B, T = idx.shape
        # Ensure sequence length does not exceed context window
        if T > self.cfg["context_length"]:
            raise ValueError(f"Sequence length {T} > context_length {self.cfg['context_length']}")

        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)  # (1,T)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        x = self.drop_emb(x)
        
        # Pass through Transformer blocks
        for block in self.trf_blocks:
            x = block(x)

        x = self.final_norm(x)
        logits = self.out_head(x)  # (B,T,V)
        return logits
