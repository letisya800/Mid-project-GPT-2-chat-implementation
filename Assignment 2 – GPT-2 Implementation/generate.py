# generate.py
"""
---------------------------------------------------------------
Text generation script for GPT-2 models.
This file:
  - downloads the official OpenAI GPT-2 TensorFlow checkpoints,
  - converts and loads them into the local PyTorch implementation,
  - and performs autoregressive text generation from a prompt.

The model receives token indices of shape (B, T) and outputs
next-token logits of shape (B, T, vocab_size). During generation,
tokens are sampled iteratively using temperature scaling and
top-k filtering.
---------------------------------------------------------------
"""
import argparse
import numpy as np
import torch
import tiktoken

from model import GPTModel
from gpt_download import download_and_load_gpt2


# Convert a raw text string into a batch of token ids
# Returns -Tensor of shape (1, T). 
def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text)
    return torch.tensor(encoded, dtype=torch.long).unsqueeze(0)  # (1, T)

# Convert token ids back into a text string.
def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())

# Parameter assignment helper
def assign(left, right):
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch. Left: {left.shape}, Right: {right.shape}")
    return torch.nn.Parameter(torch.tensor(right, device=left.device, dtype=left.dtype))


# Load TensorFlow GPT-2 weights into PyTorch model
def load_weights_into_gpt(gpt, params):
    # embeddings
    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params["wpe"])
    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params["wte"])

    # Transformer blocks
    for b in range(len(params["blocks"])):
        # qkv
        q_w, k_w, v_w = np.split(params["blocks"][b]["attn"]["c_attn"]["w"], 3, axis=-1)
        q_b, k_b, v_b = np.split(params["blocks"][b]["attn"]["c_attn"]["b"], 3, axis=-1)

        gpt.trf_blocks[b].att.W_query.weight = assign(gpt.trf_blocks[b].att.W_query.weight, q_w.T)
        gpt.trf_blocks[b].att.W_key.weight   = assign(gpt.trf_blocks[b].att.W_key.weight,   k_w.T)
        gpt.trf_blocks[b].att.W_value.weight = assign(gpt.trf_blocks[b].att.W_value.weight, v_w.T)

        gpt.trf_blocks[b].att.W_query.bias = assign(gpt.trf_blocks[b].att.W_query.bias, q_b)
        gpt.trf_blocks[b].att.W_key.bias   = assign(gpt.trf_blocks[b].att.W_key.bias,   k_b)
        gpt.trf_blocks[b].att.W_value.bias = assign(gpt.trf_blocks[b].att.W_value.bias, v_b)

        # Attention out projection
        gpt.trf_blocks[b].att.out_proj.weight = assign(
            gpt.trf_blocks[b].att.out_proj.weight,
            params["blocks"][b]["attn"]["c_proj"]["w"].T
        )
        gpt.trf_blocks[b].att.out_proj.bias = assign(
            gpt.trf_blocks[b].att.out_proj.bias,
            params["blocks"][b]["attn"]["c_proj"]["b"]
        )

        # mlp - ffn
        gpt.trf_blocks[b].ff.layers[0].weight = assign(
            gpt.trf_blocks[b].ff.layers[0].weight,
            params["blocks"][b]["mlp"]["c_fc"]["w"].T
        )
        gpt.trf_blocks[b].ff.layers[0].bias = assign(
            gpt.trf_blocks[b].ff.layers[0].bias,
            params["blocks"][b]["mlp"]["c_fc"]["b"]
        )
        gpt.trf_blocks[b].ff.layers[2].weight = assign(
            gpt.trf_blocks[b].ff.layers[2].weight,
            params["blocks"][b]["mlp"]["c_proj"]["w"].T
        )
        gpt.trf_blocks[b].ff.layers[2].bias = assign(
            gpt.trf_blocks[b].ff.layers[2].bias,
            params["blocks"][b]["mlp"]["c_proj"]["b"]
        )

        # Norms
        gpt.trf_blocks[b].norm1.scale = assign(gpt.trf_blocks[b].norm1.scale, params["blocks"][b]["ln_1"]["g"])
        gpt.trf_blocks[b].norm1.shift = assign(gpt.trf_blocks[b].norm1.shift, params["blocks"][b]["ln_1"]["b"])
        gpt.trf_blocks[b].norm2.scale = assign(gpt.trf_blocks[b].norm2.scale, params["blocks"][b]["ln_2"]["g"])
        gpt.trf_blocks[b].norm2.shift = assign(gpt.trf_blocks[b].norm2.shift, params["blocks"][b]["ln_2"]["b"])

    # Final LayerNorm
    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["g"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["b"])

    # weight tying
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte"])

"""
------------------------------------------------------------------
    Generate tokens autoregressively from a prompt.
    Args:
        model          : GPTModel (in eval mode).
        idx            : initial token ids, shape (B, T).
        max_new_tokens : number of tokens to generate.
        context_size  : sliding window size for conditioning.
        temperature   : sampling temperature (0 => greedy).
        top_k         : restrict sampling to top-k logits.
        eos_id        : optional token id that terminates generation.
    Returns:
        Tensor containing original + generated tokens.
------------------------------------------------------------------
"""
@torch.no_grad()
def generate(model, idx, max_new_tokens, context_size, temperature=1.0, top_k=50, eos_id=None):
 
    model.eval()

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        # Forward pass and keep logits for the last position
        logits = model(idx_cond)[:, -1, :]  # (B, V)

         # Top-k filtering
        if top_k is not None:
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1].unsqueeze(-1)
            logits = torch.where(logits < min_val, torch.tensor(float("-inf"), device=logits.device), logits)

        # Temperature + sample (or greedy if temp == 0)
        if temperature and temperature > 0.0:
            logits = logits / temperature
            logits = logits - logits.max(dim=-1, keepdim=True).values  # stability
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        if eos_id is not None and (idx_next == eos_id).all():
            break

        idx = torch.cat((idx, idx_next), dim=1)

    return idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="One of my favorite places to run is")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model_size", default="124M", choices=["124M", "355M", "774M", "1558M"])
    args = parser.parse_args()

    device = torch.device(args.device)
    print("Device:", device)

    # Base config 
    gpt_config = {
        "vocab_size": 50257,
        "context_length": 1024,
        "drop_rate": 0.0,  # no dropout during inference
        "qkv_bias": True,
    }

    size_to_cfg = {
        "124M":  {"emb_dim": 768,  "n_layers": 12, "n_heads": 12},
        "355M":  {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
        "774M":  {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
        "1558M": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
    }
    gpt_config.update(size_to_cfg[args.model_size])

    # download + load TF ckpt params
    settings, params = download_and_load_gpt2(model_size=args.model_size, models_dir="gpt2")

    # build model + load weights
    gpt = GPTModel(gpt_config)
    load_weights_into_gpt(gpt, params)
    gpt.to(device)
    gpt.eval()

    tokenizer = tiktoken.get_encoding("gpt2")
    torch.manual_seed(123)

    idx = text_to_token_ids(args.prompt, tokenizer).to(device)
    out = generate(gpt, idx, max_new_tokens=25, context_size=gpt_config["context_length"], temperature=1.0, top_k=50)

    print("Output text:\n", token_ids_to_text(out, tokenizer))


if __name__ == "__main__":
    main()
