from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Any
import re, pickle, torch
import torch.nn as nn
import torch.nn.functional as F

# ===== Model definition (match your printed architecture) =====
class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, num_classes, dropout, padding_idx=0, bidirectional=True):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=padding_idx)
        self.lstm = nn.LSTM(
            emb_dim, hid_dim, batch_first=True,
            bidirectional=bidirectional
        )
        out_dim = hid_dim * (2 if bidirectional else 1)
        self.drop = nn.Dropout(dropout)
        self.attn = nn.Linear(out_dim, 1)         # -> (B,T,1)
        self.fc = nn.Linear(out_dim, num_classes) # -> (B,C)

    def forward(self, x, return_attn: bool = False):
        # x: (B,T)
        e = self.emb(x)              # (B,T,E)
        h, _ = self.lstm(e)          # (B,T,H*)
        h = self.drop(h)

        scores = self.attn(h).squeeze(-1)         # (B,T)
        attn = torch.softmax(scores, dim=-1)      # (B,T)
        ctx = (h * attn.unsqueeze(-1)).sum(dim=1) # (B,H*)
        logits = self.fc(ctx)                     # (B,C)

        if return_attn:
            return logits, attn
        return logits

# ===== Preprocess utils (same idea as your notebook) =====
TGT_BEGIN, TGT_END = "tgtbegin", "tgtend"
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

def simple_tokenize(s: str):
    return _TOKEN_RE.findall((s or "").lower())

def inject_by_find(text: str, term: str):
    m = re.search(re.escape(term), text, flags=re.IGNORECASE)
    if not m:
        return f"{text} {TGT_BEGIN} {term} {TGT_END}"
    a, b = m.start(), m.end()
    return text[:a] + f" {TGT_BEGIN} " + text[a:b] + f" {TGT_END} " + text[b:]

def crop_tokens_around_marker(toks, left=80, right=80):
    try:
        i = toks.index(TGT_BEGIN)
    except ValueError:
        return toks
    j = None
    for k in range(i + 1, min(len(toks), i + 120)):
        if toks[k] == TGT_END:
            j = k
            break
    if j is None:
        return toks
    L = max(0, i - left)
    R = min(len(toks), j + right + 1)
    return toks[L:R]

def encode_tokens(toks, vocab, max_len=256, pad_id=0, unk_id=1):
    ids = [vocab.get(t, unk_id) for t in toks][:max_len]
    ids += [pad_id] * (max_len - len(ids))
    return ids

# ===== FastAPI =====
app = FastAPI(title="ABSA Stage-2 LSTM Demo")

class AnalyzeRequest(BaseModel):
    text: str
    terms: List[str]

# Load once at startup
with open("saved_models/lstm_stage2_aspect.pkl", "rb") as f:
    bundle = pickle.load(f)

vocab = bundle["vocab"]
id2pol = bundle["id2pol"]
cfg = bundle["model_cfg"]
state_dict = bundle["state_dict"]
MAX_LEN = int(bundle.get("max_len", 256))

model = BiLSTMClassifier(
    vocab_size=cfg["vocab_size"],
    emb_dim=cfg["emb_dim"],
    hid_dim=cfg["hid_dim"],
    num_classes=cfg["num_classes"],
    dropout=cfg["dropout"],
    padding_idx=0,
    bidirectional=True
)
model.load_state_dict(state_dict)
model.eval()

@torch.no_grad()
def run_one(text: str, term: str) -> Dict[str, Any]:
    injected = inject_by_find(text, term)
    toks_full = simple_tokenize(injected)
    toks_crop = crop_tokens_around_marker(toks_full, left=80, right=80)

    ids = encode_tokens(toks_crop, vocab, max_len=MAX_LEN)
    x = torch.tensor([ids], dtype=torch.long)

    logits, attn = model(x, return_attn=True)
    probs = F.softmax(logits, dim=-1).squeeze(0).cpu().tolist()
    pred_id = int(torch.argmax(logits, dim=-1).item())
    pred_label = id2pol[pred_id]

    # top tokens by attention (ignore PAD)
    attn_np = attn.squeeze(0).cpu().tolist()
    pairs = [(t, float(a)) for t, a, i in zip(toks_crop, attn_np, ids) if i != 0]
    top = sorted(pairs, key=lambda x: x[1], reverse=True)[:12]

    return {
        "term": term,
        "pred": pred_label,
        "probs": probs,
        "steps": {
            "injected_text": injected,
            "tokens_full": toks_full[:200],        # cap to keep JSON light
            "tokens_crop": toks_crop[:200],
            "token_ids_head": ids[:60],            # show first 60 ids
            "top_attention_tokens": top
        }
    }

@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    results = [run_one(req.text, term) for term in req.terms]
    return {
        "input": {"text": req.text, "terms": req.terms},
        "results": results
    }
