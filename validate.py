#!/usr/bin/env python3
"""Quick validation: compare reference PyTorch logits vs C model top-5 output."""
import sys

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT   = "The capital of France is"

def run():
    import torch, math
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {MODEL_ID} ...")
    tok   = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32,
                                                  trust_remote_code=True)
    model.eval()

    ids = tok.encode(PROMPT, add_special_tokens=True)
    print(f"Token IDs: {ids}")
    for i, t in enumerate(ids):
        print(f"  [{i}] {t} = {repr(tok.decode([t]))}")

    sd = model.state_dict()
    e785 = sd['model.embed_tokens.weight'][785].float()
    print(f"\nDEBUG embed[785] sum={e785.sum():.6f}  first3={e785[0]:.6f} {e785[1]:.6f} {e785[2]:.6f}")
    rms0 = sd['model.layers.0.input_layernorm.weight'].float()
    print(f"DEBUG rms_att[0] sum={rms0.sum():.6f}")

    acts = {}
    def hook0(mod, inp, out):  acts['l0']  = out[0].detach()
    def hook23(mod, inp, out): acts['l23'] = out[0].detach()
    h0  = model.model.layers[0].register_forward_hook(hook0)
    h23 = model.model.layers[23].register_forward_hook(hook23)

    input_ids = torch.tensor([ids])
    with torch.no_grad():
        out = model(input_ids)
    h0.remove(); h23.remove()

    def dump_act(key, pos_idx, label):
        t = acts[key].float()
        while t.dim() > 2: t = t[0]
        row = t[pos_idx].tolist()
        print(f"DEBUG {label}: sum={sum(row):.6f} first5= {row[0]:.6f} {row[1]:.6f} {row[2]:.6f} {row[3]:.6f} {row[4]:.6f}")
    dump_act('l0',  0, 'x after layer0  pos0')
    dump_act('l23', 0, 'x after layer23 pos0')
    dump_act('l0',  4, 'x after layer0  pos4')
    dump_act('l23', 4, 'x after layer23 pos4')

    # --- Compute Q, K at layer 0 manually from weights ---
    # Input to layer 0: embed[token]
    cfg = model.config
    n_heads    = cfg.num_attention_heads    # 14
    n_kv_heads = cfg.num_key_value_heads    # 2
    head_dim   = cfg.hidden_size // n_heads  # 64
    hidden_dim = cfg.hidden_size             # 896

    def rmsnorm(x, w, eps=1e-6):
        rms = (x.float().pow(2).mean() + eps).sqrt()
        return (x.float() / rms) * w.float()

    def rope_1d(x, pos, theta=1_000_000.0):
        """Apply RoPE to x (head_dim,) at position pos."""
        half = head_dim // 2
        inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) * 2 / head_dim))
        angles = pos * inv_freq
        cos_a, sin_a = angles.cos(), angles.sin()
        x0, x1 = x[:half], x[half:]
        return torch.cat([x0 * cos_a - x1 * sin_a, x0 * sin_a + x1 * cos_a])

    l = 0
    rms_w = sd[f'model.layers.{l}.input_layernorm.weight'].float()
    wq    = sd[f'model.layers.{l}.self_attn.q_proj.weight'].float()  # (896, 896)
    bq    = sd[f'model.layers.{l}.self_attn.q_proj.bias'].float()    # (896,)
    wk    = sd[f'model.layers.{l}.self_attn.k_proj.weight'].float()  # (128, 896)
    bk    = sd[f'model.layers.{l}.self_attn.k_proj.bias'].float()    # (128,)

    embeds = sd['model.embed_tokens.weight'].float()

    def get_qk(tok_idx, pos):
        x = embeds[tok_idx]
        xb = rmsnorm(x, rms_w)
        q = wq @ xb + bq   # (896,)
        k = wk @ xb + bk   # (128,)
        # RoPE: apply per-head
        q_heads = q.view(n_heads, head_dim)
        k_heads = k.view(n_kv_heads, head_dim)
        q_rot = torch.stack([rope_1d(q_heads[h], pos) for h in range(n_heads)])
        k_rot = torch.stack([rope_1d(k_heads[h], pos) for h in range(n_kv_heads)])
        return q_rot, k_rot

    # K at layer 0, pos 0 (kv_head 0)
    _, k0 = get_qk(ids[0], 0)
    print(f"\nDEBUG k_cache[l0,pos0,kv0] first5= {k0[0,0]:.6f} {k0[0,1]:.6f} {k0[0,2]:.6f} {k0[0,3]:.6f} {k0[0,4]:.6f}")

    # K at layer 0, pos 4 (kv_head 0)
    _, k4 = get_qk(ids[4], 4)
    print(f"DEBUG k_cache[l0,pos4,kv0] first5= {k4[0,0]:.6f} {k4[0,1]:.6f} {k4[0,2]:.6f} {k4[0,3]:.6f} {k4[0,4]:.6f}")

    # Q at layer 0, pos 4, head 0 (after RoPE)
    q4, _ = get_qk(ids[4], 4)
    print(f"DEBUG q[l0,pos4,h0] first5= {q4[0,0]:.6f} {q4[0,1]:.6f} {q4[0,2]:.6f} {q4[0,3]:.6f} {q4[0,4]:.6f}")

    # Attention scores for head 0, pos 4, attending to positions 0..4
    kv_group = n_heads // n_kv_heads  # 7
    print(f"DEBUG attn_scores l0 h0 (kv_h=0) pre-softmax scaled:")
    scores = []
    for t in range(5):
        _, kt = get_qk(ids[t], t)
        sc = (q4[0] * kt[0]).sum().item() / math.sqrt(head_dim)
        scores.append(sc)
        print(f"  t={t}: {sc:.6f}")
    # softmax
    import numpy as np
    s_max = max(scores)
    exp_s = [math.exp(s - s_max) for s in scores]
    s_sum = sum(exp_s)
    softmax_scores = [e / s_sum for e in exp_s]
    print(f"DEBUG attn_softmax[l0,pos4,h0] t=0..4: {softmax_scores[0]:.6f} {softmax_scores[1]:.6f} {softmax_scores[2]:.6f} {softmax_scores[3]:.6f} {softmax_scores[4]:.6f}")

    logits = out.logits[0, -1]
    top5 = torch.topk(logits, 5)
    print(f"\nReference top-5 next tokens after: {repr(PROMPT)}")
    for v, idx in zip(top5.values, top5.indices):
        print(f"  id={idx.item():7d}  logit={v.item():.4f}  text={repr(tok.decode([idx.item()]))}")

if __name__ == "__main__":
    try:
        import torch
        from transformers import AutoModelForCausalLM
        run()
    except ImportError as e:
        sys.exit(f"Missing dep: {e}")
