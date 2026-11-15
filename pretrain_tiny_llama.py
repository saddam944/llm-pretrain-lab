"""Pretraining an LLM from scratch: a ~1M-parameter Llama-style model on CPU.
Steps: data -> tokenizer -> model (RMSNorm, GQA+RoPE, SwiGLU, residuals, tied LM head)
       -> next-token cross-entropy loss -> perplexity -> generate.
"""
import math, os, time
import torch, torch.nn as nn, torch.nn.functional as F
from datasets import load_dataset
from tokenizers import ByteLevelBPETokenizer

torch.manual_seed(0)
dev = "cpu"

# ---- config: small enough for a laptop CPU ----
VOCAB, CTX = 4096, 128                 # vocabulary size, context length (tokens)
D, LAYERS, HEADS, KV_HEADS = 128, 4, 4, 2   # 4 query heads share 2 key/value heads (GQA)
STEPS, BATCH, LR = 1500, 32, 3e-3

# ---- 1) Data: simple English stories ----
if not os.path.exists("stories.txt"):
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    with open("stories.txt", "w", encoding="utf-8") as f:
        for i, row in enumerate(ds):
            if i >= 20_000:
                break
            f.write(row["text"].replace("\n", " ").strip() + "\n")

# ---- 2) Tokenizer: byte-level BPE, as in the tokenizer lab ----
tok = ByteLevelBPETokenizer()
tok.train(["stories.txt"], vocab_size=VOCAB, min_frequency=2, special_tokens=["<eos>"])
EOS = tok.token_to_id("<eos>")
lines = open("stories.txt", encoding="utf-8").read().splitlines()
ids = [t for enc in tok.encode_batch(lines) for t in enc.ids + [EOS]]
data = torch.tensor(ids)
split = int(0.95 * len(data))
train_data, val_data = data[:split], data[split:]
print(f"{len(data):,} tokens  (train {split:,} / val {len(data) - split:,})")

def get_batch(d):
    # No labels needed: the target is the input shifted one token to the left.
    ix = torch.randint(len(d) - CTX - 1, (BATCH,))
    x = torch.stack([d[i:i + CTX] for i in ix])
    y = torch.stack([d[i + 1:i + CTX + 1] for i in ix])
    return x.to(dev), y.to(dev)

# ---- 3) Model: one Llama-style block, repeated LAYERS times ----
class RMSNorm(nn.Module):           # replaces LayerNorm: rescale only, no mean subtraction
    def __init__(self, d, eps=1e-6):
        super().__init__(); self.eps, self.w = eps, nn.Parameter(torch.ones(d))
    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

def rope(x, base=10_000):           # rotate pairs of dims by a position-dependent angle
    T, hd = x.shape[-2], x.shape[-1]
    freqs = 1.0 / base ** (torch.arange(0, hd, 2, device=x.device) / hd)
    ang = torch.arange(T, device=x.device)[:, None] * freqs[None]      # (T, hd/2)
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)

class Attention(nn.Module):         # causal self-attention with GQA + RoPE
    def __init__(self):
        super().__init__(); self.hd = D // HEADS
        self.q = nn.Linear(D, HEADS * self.hd, bias=False)
        self.kv = nn.Linear(D, 2 * KV_HEADS * self.hd, bias=False)  # fewer K/V heads
        self.o = nn.Linear(D, D, bias=False)
    def forward(self, x):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, HEADS, self.hd).transpose(1, 2)            # (B,H,T,hd)
        k, v = self.kv(x).view(B, T, 2, KV_HEADS, self.hd).permute(2, 0, 3, 1, 4)
        q, k = rope(q), rope(k)                                             # positions
        rep = HEADS // KV_HEADS                                             # share K/V
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)         # no peeking ahead
        return self.o(y.transpose(1, 2).reshape(B, T, D))

class SwiGLU(nn.Module):            # gated FFN, hidden ~2.7*d instead of ReLU with 4*d
    def __init__(self, hidden=int(8 * D / 3)):
        super().__init__()
        self.gate = nn.Linear(D, hidden, bias=False)
        self.up = nn.Linear(D, hidden, bias=False)
        self.down = nn.Linear(hidden, D, bias=False)
    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

class Block(nn.Module):             # pre-norm: normalise BEFORE each sub-layer, then add residual
    def __init__(self):
        super().__init__()
        self.n1, self.attn, self.n2, self.ffn = RMSNorm(D), Attention(), RMSNorm(D), SwiGLU()
    def forward(self, x):
        x = x + self.attn(self.n1(x))    # residual 1
        return x + self.ffn(self.n2(x))  # residual 2

class TinyLlama(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D)                       # token embeddings
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.norm = RMSNorm(D)                                  # final RMSNorm
        self.head = nn.Linear(D, VOCAB, bias=False)             # LM head
        self.head.weight = self.emb.weight                      # weight tying (like GPT-2)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
    def forward(self, idx, targets=None):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.norm(x))                        # scores over the whole vocab
        loss = None
        if targets is not None:  # cross-entropy vs true next token, averaged over all positions
            loss = F.cross_entropy(logits.view(-1, VOCAB), targets.view(-1))
        return logits, loss

model = TinyLlama().to(dev)
print(f"{sum(p.numel() for p in model.parameters()):,} parameters")

@torch.no_grad()
def next_token_probs(prompt, k=5):  # the slide's "The cat sat on the" -> P(next token)
    model.eval()
    logits, _ = model(torch.tensor([tok.encode(prompt).ids], device=dev))
    p = logits[0, -1].softmax(-1)
    top = p.topk(k)
    model.train()
    return "  ".join(f"{tok.decode([i])!r}:{v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist()))

@torch.no_grad()
def eval_loss(iters=20):
    model.eval()
    l = sum(model(*get_batch(val_data))[1].item() for _ in range(iters)) / iters
    model.train()
    return l

@torch.no_grad()
def generate(prompt, n=60, temp=0.8):
    model.eval()
    idx = torch.tensor([tok.encode(prompt).ids], device=dev)
    for _ in range(n):
        logits, _ = model(idx[:, -CTX:])
        nxt = torch.multinomial((logits[0, -1] / temp).softmax(-1), 1)
        if nxt.item() == EOS:
            break
        idx = torch.cat([idx, nxt[None]], 1)
    model.train()
    return tok.decode(idx[0].tolist())

PROMPT = "The cat sat on the"
print("before training:", next_token_probs(PROMPT))

# ---- 4) Training loop: AdamW, warmup + cosine decay ----
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1)
lr_at = lambda s: LR * min(1, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * s / STEPS))
t0 = time.time()
for step in range(STEPS + 1):
    if step % 100 == 0:   # perplexity = exp(loss): starts near VOCAB, should fall a lot
        vl = eval_loss()
        print(f"step {step:5d} | val loss {vl:.3f} | perplexity {math.exp(vl):8.1f} | {time.time() - t0:5.0f}s")
    if step == STEPS:
        break
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    _, loss = model(*get_batch(train_data))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

# ---- 5) Results ----
print("\nafter training: ", next_token_probs(PROMPT))
print("\nsample:", generate("Once upon a time"))
torch.save(model.state_dict(), "tiny_llama.pt")
