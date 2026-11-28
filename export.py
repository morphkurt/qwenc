#!/usr/bin/env python3
"""
Export Qwen2.5-0.5B-Instruct weights + tokenizer to a flat binary file
that qwen.c can load directly.

Usage:
    pip install torch transformers
    python3 export.py                        # writes qwen2.5-0.5b.bin
    python3 export.py /path/to/output.bin
    python3 export.py output.bin Qwen/Qwen2.5-0.5B   # base model
"""

import sys, struct, os
import numpy as np

MAGIC   = 0x716B656E   # "qken"
VERSION = 2            # 1=float32, 2=float16
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_SEQ = 2048   # cap context length to save KV-cache RAM


def write_f16(f, arr):
    a = np.asarray(arr, dtype=np.float16)
    f.write(a.tobytes())
    mb = a.nbytes / 1024 / 1024
    print(f"    {a.shape}  {mb:.1f} MB")


def _build_byte_decoder():
    """GPT-2 ByteLevel Unicode char → raw byte value."""
    bs = (list(range(ord("!"), ord("~")+1)) +
          list(range(ord("¡"), ord("¬")+1)) +
          list(range(ord("®"), ord("ÿ")+1)))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}

_BYTE_DECODER = _build_byte_decoder()

def vocab_to_bytes(s):
    """Convert a GPT-2 ByteLevel-encoded vocab string to raw bytes."""
    out = bytearray()
    for ch in s:
        if ch in _BYTE_DECODER:
            out.append(_BYTE_DECODER[ch])
        else:
            out.extend(ch.encode("utf-8"))
    return bytes(out)


def stack_layers(sd, pattern, n_layers):
    """Return (n_layers, *orig_shape) float32 array."""
    arrs = [sd[pattern.format(l=l)].astype(np.float32) for l in range(n_layers)]
    return np.stack(arrs, axis=0)


def export(out_path=None, model_id=None):
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        sys.exit("Install deps:  pip install torch transformers")

    out_path = out_path or "qwen2.5-0.5b.bin"
    model_id = model_id or DEFAULT_MODEL

    print(f"Loading tokenizer  {model_id} ...")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    print(f"Loading model      {model_id} ...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, trust_remote_code=True,
        low_cpu_mem_usage=True)
    model.eval()

    c = model.config
    dim        = c.hidden_size
    hidden_dim = c.intermediate_size
    n_layers   = c.num_hidden_layers
    n_heads    = c.num_attention_heads
    n_kv_heads = c.num_key_value_heads
    vocab_size = c.vocab_size
    seq_len    = min(getattr(c, "max_position_embeddings", 32768), MAX_SEQ)
    head_size  = dim // n_heads

    print(f"  dim={dim}  hidden={hidden_dim}  layers={n_layers}  "
          f"heads={n_heads}  kv_heads={n_kv_heads}  "
          f"vocab={vocab_size}  seq={seq_len}")

    # Build a name->tensor lookup without converting to float32 yet
    raw_sd = {k: v for k, v in model.state_dict().items()}

    def get(key):
        return raw_sd[key].float().numpy().astype(np.float32)

    def stack_raw(pattern, n):
        arrs = [get(pattern.format(l=l)) for l in range(n)]
        return np.stack(arrs, axis=0)

    with open(out_path, "wb") as f:

        # ---- Header ----
        f.write(struct.pack("<II", MAGIC, VERSION))
        f.write(struct.pack("<8i", dim, hidden_dim, n_layers, n_heads,
                            n_kv_heads, vocab_size, seq_len, head_size))

        # ---- Weights ----
        print("Writing weights ...")

        # Token embedding table  (vocab_size, dim)
        write_f16(f, get("model.embed_tokens.weight"))

        # Per-layer weights stacked as (n_layers, ...)
        p = "model.layers.{l}."

        # rms_att  (n_layers, dim)
        write_f16(f, stack_raw(p + "input_layernorm.weight",       n_layers))
        # wq  (n_layers, n_heads*head_size, dim)
        write_f16(f, stack_raw(p + "self_attn.q_proj.weight",      n_layers))
        # bq  (n_layers, n_heads*head_size)
        write_f16(f, stack_raw(p + "self_attn.q_proj.bias",        n_layers))
        # wk  (n_layers, n_kv_heads*head_size, dim)
        write_f16(f, stack_raw(p + "self_attn.k_proj.weight",      n_layers))
        # bk  (n_layers, n_kv_heads*head_size)
        write_f16(f, stack_raw(p + "self_attn.k_proj.bias",        n_layers))
        # wv  (n_layers, n_kv_heads*head_size, dim)
        write_f16(f, stack_raw(p + "self_attn.v_proj.weight",      n_layers))
        # bv  (n_layers, n_kv_heads*head_size)
        write_f16(f, stack_raw(p + "self_attn.v_proj.bias",        n_layers))
        # wo  (n_layers, dim, n_heads*head_size)
        write_f16(f, stack_raw(p + "self_attn.o_proj.weight",      n_layers))
        # rms_ffn  (n_layers, dim)
        write_f16(f, stack_raw(p + "post_attention_layernorm.weight", n_layers))
        # w_gate  (n_layers, hidden_dim, dim)
        write_f16(f, stack_raw(p + "mlp.gate_proj.weight",         n_layers))
        # w_up    (n_layers, hidden_dim, dim)
        write_f16(f, stack_raw(p + "mlp.up_proj.weight",           n_layers))
        # w_down  (n_layers, dim, hidden_dim)
        write_f16(f, stack_raw(p + "mlp.down_proj.weight",         n_layers))

        # Final RMSNorm  (dim,)
        write_f16(f, get("model.norm.weight"))
        # LM head  (vocab_size, dim)
        write_f16(f, get("lm_head.weight"))

        # ---- Tokenizer ----
        print("Writing tokenizer ...")
        vocab_dict = tok.get_vocab()
        # Also include any added tokens (special tokens not in base vocab)
        added = getattr(tok, "added_tokens_encoder", {})
        vocab_dict.update(added)
        # Build array indexed by token_id (always write vocab_size entries)
        vocab_array = [""] * vocab_size
        for token_str, token_id in vocab_dict.items():
            if 0 <= token_id < vocab_size:
                vocab_array[token_id] = token_str
        f.write(struct.pack("<i", vocab_size))
        for token_str in vocab_array:
            # Convert GPT-2 ByteLevel encoding → raw bytes
            token_bytes = vocab_to_bytes(token_str) if token_str else b""
            f.write(struct.pack("<i", len(token_bytes)))
            f.write(token_bytes)
        print(f"    vocab size: {vocab_size}")

        # Merge rules (optional — the C greedy encoder does not use them,
        # but they are stored so a future BPE encoder can read them)
        merges = []
        backend = getattr(tok, "backend_tokenizer", None)
        if backend is not None:
            raw = getattr(backend.model, "merges", [])
            for m in raw:
                parts = m.split(" ") if isinstance(m, str) else list(m)
                if len(parts) == 2:
                    l_id = vocab_dict.get(parts[0], -1)
                    r_id = vocab_dict.get(parts[1], -1)
                    if l_id >= 0 and r_id >= 0:
                        merges.append((l_id, r_id))

        f.write(struct.pack("<i", len(merges)))
        for left, right in merges:
            f.write(struct.pack("<ii", left, right))
        print(f"    merge rules: {len(merges)}")

        # Special token ids
        bos = tok.bos_token_id if tok.bos_token_id is not None else 151643
        eos = tok.eos_token_id if tok.eos_token_id is not None else 151645
        f.write(struct.pack("<ii", bos, eos))
        print(f"    bos={bos}  eos={eos}")

    size_gb = os.path.getsize(out_path) / 1024**3
    print(f"\nDone  →  {out_path}  ({size_gb:.2f} GB)")
    print("Run:  ./qwen", out_path, '"Once upon a time"', "0.0 200")


if __name__ == "__main__":
    out  = sys.argv[1] if len(sys.argv) > 1 else None
    mid  = sys.argv[2] if len(sys.argv) > 2 else None
    export(out, mid)
