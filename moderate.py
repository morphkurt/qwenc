#!/usr/bin/env python3
"""
Content moderation classifier using Qwen2.5-0.5B embeddings.

Pipeline:
  1. Download OpenAI moderation dataset (1680 examples)
  2. Extract embeddings via mean-pool of last hidden state
  3. Train logistic regression on top of embeddings
  4. Evaluate on 20% held-out split
  5. Export weights to moderate.bin for use in qwen.c

Usage:
  python3 moderate.py              # train and export
  python3 moderate.py --test "msg" # score a message
"""

import sys, struct, os
import numpy as np

MODEL_ID  = "Qwen/Qwen2.5-3B-Instruct"
DATA_OAI  = "mmathys/openai-moderation-api-evaluation"
DATA_LMSYS = "lmsys/toxic-chat"
EMB_OAI   = "moderate_embeddings_3b.npz"
EMB_LMSYS = "moderate_embeddings_lmsys_3b.npz"
OUT_BIN   = "moderate.bin"
BATCH     = 16

# Unified category names used in the combined dataset
CATEGORIES = ["sexual", "hate", "violence", "harassment",
              "self-harm", "sexual/minors", "hate/threatening", "violence/graphic"]

# Mapping from OpenAI moderation dataset column names → unified
OAI_MAP = {
    "S": "sexual", "H": "hate", "V": "violence", "HR": "harassment",
    "SH": "self-harm", "S3": "sexual/minors", "H2": "hate/threatening", "V2": "violence/graphic",
}

# ---------------------------------------------------------------------------

def get_device():
    import torch
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"device: CUDA ({name})")
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        print("device: MPS (Apple Silicon GPU)")
        return torch.device("mps")
    print("device: CPU")
    return torch.device("cpu")


def extract_embeddings(texts, model, tokenizer, device):
    import torch
    model.eval()
    all_emb = []
    for i in range(0, len(texts), BATCH):
        batch = texts[i : i + BATCH]
        enc = tokenizer(batch, return_tensors="pt", padding=True,
                        truncation=True, max_length=256).to(device)
        with torch.no_grad():
            out = model(**enc)
        hs   = out.last_hidden_state.float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        emb  = (hs * mask).sum(1) / mask.sum(1)
        all_emb.append(emb.cpu().numpy())
        if (i // BATCH) % 10 == 0:
            print(f"  [{i+len(batch)}/{len(texts)}]", flush=True)
    return np.vstack(all_emb).astype(np.float32)


def load_model_once():
    import torch
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
    device = get_device()
    tok    = AutoTokenizer.from_pretrained(MODEL_ID)
    if device.type == "cuda":
        bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModel.from_pretrained(MODEL_ID, quantization_config=bnb_cfg,
                                          device_map="auto")
    else:
        model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.float16)
        model = model.to(device)
    return model, tok, device


def load_or_embed():
    import json
    from datasets import load_dataset

    # --- Dataset 1: OpenAI moderation (1680 examples) ---
    print("Loading OpenAI moderation dataset ...")
    ds1    = load_dataset(DATA_OAI, split="train")
    texts1 = list(ds1["prompt"])
    labs1  = np.array([[int(row[k] or 0) for k in OAI_MAP.keys()] for row in ds1],
                      dtype=np.int32)

    if os.path.exists(EMB_OAI):
        print(f"  cached embeddings: {EMB_OAI}")
        embs1 = np.load(EMB_OAI)["embeddings"]
    else:
        print(f"  embedding {len(texts1)} examples ...")
        model, tok, device = load_model_once()
        embs1 = extract_embeddings(texts1, model, tok, device)
        np.savez(EMB_OAI, embeddings=embs1)
        print(f"  cached to {EMB_OAI}")

    # --- Dataset 2: lmsys/toxic-chat (5082 + 5083 examples) ---
    print("Loading lmsys/toxic-chat dataset ...")
    ds2a = load_dataset(DATA_LMSYS, "toxicchat0124", split="train")
    ds2b = load_dataset(DATA_LMSYS, "toxicchat0124", split="test")
    ds2  = list(ds2a) + list(ds2b)
    texts2 = [row["user_input"] for row in ds2]

    # Parse openai_moderation JSON → per-category binary labels (threshold 0.5)
    def parse_oai(s):
        try:
            pairs = json.loads(s)
            d = {k: v for k, v in pairs}
        except Exception:
            d = {}
        return [int(d.get(c, 0.0) >= 0.5) for c in CATEGORIES]

    labs2 = np.array([parse_oai(row["openai_moderation"]) for row in ds2],
                     dtype=np.int32)

    if os.path.exists(EMB_LMSYS):
        print(f"  cached embeddings: {EMB_LMSYS}")
        embs2 = np.load(EMB_LMSYS)["embeddings"]
    else:
        print(f"  embedding {len(texts2)} examples ...")
        model, tok, device = load_model_once()
        embs2 = extract_embeddings(texts2, model, tok, device)
        np.savez(EMB_LMSYS, embeddings=embs2)
        print(f"  cached to {EMB_LMSYS}")

    # --- Combine ---
    embs   = np.vstack([embs1, embs2])
    labels = np.vstack([labs1, labs2])
    print(f"\nCombined: {len(embs)} examples, {labels.sum(axis=0)} positives per category")
    return embs, labels


def train(embs, labels):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import normalize

    embs_n = normalize(embs)

    # --- Per-category classifiers trained on full dataset ---
    cat_clfs = {}
    print("Training per-category classifiers (full dataset) ...")
    for i, cat in enumerate(CATEGORIES):
        y = labels[:, i]
        if y.sum() < 5:
            print(f"  {cat}: too few positives ({y.sum()}), skipping")
            continue
        c = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
        c.fit(embs_n, y)
        scores = c.predict_proba(embs_n[y == 1])[:, 1]
        print(f"  {cat:20s}  positives={y.sum():3d}  "
              f"mean_score={scores.mean():.3f}  >0.5={(scores > 0.5).mean():.2f}")
        cat_clfs[cat] = c

    return None, cat_clfs, embs_n


def export(clf, cat_clfs, embs_n):
    """
    Write moderate.bin:
      magic:      uint32  0x6D6F6472  "modr"
      n_features: int32   896
      n_binary:   int32   1  (binary clean/flagged)
      n_cats:     int32   len(cat_clfs)
      -- binary classifier --
      weights:    float32[896]
      bias:       float32[1]
      threshold:  float32  (default 0.5)
      -- per-category classifiers --
      for each:
        name_len: int32
        name:     char[name_len]
        weights:  float32[896]
        bias:     float32[1]
    """
    n_feat = embs_n.shape[1]  # 896

    with open(OUT_BIN, "wb") as f:
        f.write(struct.pack("<I", 0x6D6F6472))   # magic
        f.write(struct.pack("<i", n_feat))
        f.write(struct.pack("<i", 0))             # n_binary (none)
        f.write(struct.pack("<i", len(cat_clfs))) # n_cats

        # per-category
        for cat, c in cat_clfs.items():
            name = cat.encode()
            f.write(struct.pack("<i", len(name)))
            f.write(name)
            f.write(c.coef_[0].astype(np.float32).tobytes())
            f.write(c.intercept_.astype(np.float32).tobytes())

    kb = os.path.getsize(OUT_BIN) / 1024
    print(f"\nExported {OUT_BIN} ({kb:.1f} KB)")


def test_message(msg):
    """Score a single message using saved moderate.bin + live embedding."""
    import torch, struct
    from sklearn.preprocessing import normalize

    model, tok, device = load_model_once()
    embs  = extract_embeddings([msg], model, tok, device)  # (1, 896)
    embs_n = normalize(embs)

    with open(OUT_BIN, "rb") as f:
        magic, = struct.unpack("<I", f.read(4))
        assert magic == 0x6D6F6472
        n_feat, n_bin, n_cats = struct.unpack("<iii", f.read(12))

        # skip any binary classifiers (n_bin is 0 in current format)
        for _ in range(n_bin):
            f.read(n_feat * 4 + 8)  # weights + bias + threshold

        print(f"\nScores for: {repr(msg)}")
        for _ in range(n_cats):
            nlen, = struct.unpack("<i", f.read(4))
            name = f.read(nlen).decode()
            cw = np.frombuffer(f.read(n_feat * 4), dtype=np.float32)
            cb, = struct.unpack("<f", f.read(4))
            dot = np.dot(embs_n[0], cw) + cb
            cs = float(1 / (1 + np.exp(-dot)))
            flag = " <-- FLAGGED" if cs >= 0.3 else ""
            print(f"  {name:20s}  {cs:.4f}{flag}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        msg = sys.argv[2] if len(sys.argv) > 2 else input("Message: ")
        test_message(msg)
    else:
        embs, labels = load_or_embed()
        clf, cat_clfs, embs_n = train(embs, labels)
        export(clf, cat_clfs, embs_n)
