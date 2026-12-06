"""Step 3 - Model: pre-train a small Llama-style decoder from scratch on Finnish Wikipedia.

The model is transformers' LlamaForCausalLM (RMSNorm, grouped-query attention + RoPE, SwiGLU,
pre-norm residuals, tied input/output embeddings), built from a config with random weights and
trained with a plain PyTorch loop. Saving it in this format means the published model loads with
AutoModelForCausalLM.from_pretrained(...).

Runs on one AMD MI250X GCD on LUMI-G (ROCm PyTorch uses the "cuda" device name),
an NVIDIA GPU (e.g. Colab), Apple MPS, or CPU.

Quick local smoke test (a minute on a laptop):
    python pretrain_tiny_llama.py --steps 20 --d 64 --layers 2 --heads 4 --kv-heads 2 --ffn 128 --batch 8

Outputs
    checkpoints/finnish-tiny-gpt/   model + tokenizer, ready for push_to_hub.py
    results/model.json              settings, loss curve, perplexity, samples
    results/train_log.csv           validation loss every --eval-every steps
"""
import argparse
import contextlib
import csv
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

PROMPTS = ["Suomi on", "Helsinki on", "Talvella", "Suomen pääkaupunki on"]
FACT_PROMPT, FACT_ANSWER = "Suomen pääkaupunki on", "Helsinki"  # used as a failure probe


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data")
    p.add_argument("--tokenizer", default="auto", help="path, or 'auto' = best one in results/tokenizers.json")
    p.add_argument("--out", default="checkpoints/finnish-tiny-gpt")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    # model
    p.add_argument("--ctx", type=int, default=256)
    p.add_argument("--d", type=int, default=384)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--ffn", type=int, default=1024)
    # training
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=20, help="validation batches for periodic evals")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-bf16", action="store_true", help="disable bfloat16 autocast on GPU")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_tokenizer(arg):
    if arg != "auto":
        return arg
    best = json.loads(Path("results/tokenizers.json").read_text(encoding="utf-8"))["best"]
    return f"tokenizers/{best}"


def encode_file(tok, path):
    """Whole file -> one long stream of token ids, articles separated by <eos>."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    ids = []
    for enc in tok.backend_tokenizer.encode_batch(lines, add_special_tokens=False):
        ids.extend(enc.ids)
        ids.append(tok.eos_token_id)
    return torch.tensor(ids, dtype=torch.int32)


def get_batch(data, batch, ctx, gen, device):
    # Target = input shifted one token to the left (next-token prediction).
    ix = torch.randint(len(data) - ctx - 1, (batch,), generator=gen)
    x = torch.stack([data[i:i + ctx] for i in ix]).long()
    y = torch.stack([data[i + 1:i + ctx + 1] for i in ix]).long()
    return x.to(device), y.to(device)


@torch.no_grad()
def evaluate(model, data, ctx, batch, device, amp, max_batches=None):
    """Mean next-token loss over fixed, non-overlapping validation windows (deterministic)."""
    model.eval()
    starts = torch.arange((len(data) - 1) // ctx) * ctx
    if max_batches:
        starts = starts[:max_batches * batch]
    total, count = 0.0, 0
    for i in range(0, len(starts), batch):
        s = starts[i:i + batch]
        x = torch.stack([data[j:j + ctx] for j in s]).long().to(device)
        y = torch.stack([data[j + 1:j + ctx + 1] for j in s]).long().to(device)
        with amp():
            logits = model(input_ids=x).logits
        total += F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum").item()
        count += y.numel()
    model.train()
    return total / count


@torch.no_grad()
def generate(model, tok, prompt, device, sample=True, n=60):
    model.eval()
    enc = tok(prompt, return_tensors="pt")
    out = model.generate(
        input_ids=enc["input_ids"].to(device),
        attention_mask=enc["attention_mask"].to(device),
        max_new_tokens=n,
        do_sample=sample,
        temperature=0.8 if sample else None,
        top_k=50 if sample else None,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    model.train()
    return tok.decode(out[0], skip_special_tokens=True)


def repeated_trigram_pct(text):
    """Share of word 3-grams that already appeared earlier: a simple repetition measure."""
    w = text.split()
    grams = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
    return round(100 * (1 - len(set(grams)) / len(grams)), 1) if grams else 0.0


def main():
    a = parse_args()
    set_seed(a.seed)
    device = pick_device(a.device)
    use_bf16 = device == "cuda" and not a.no_bf16
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_bf16 else contextlib.nullcontext
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else device
    print(f"device: {device_name}  bf16: {use_bf16}")

    # ---- data ----
    tok_path = resolve_tokenizer(a.tokenizer)
    tok = AutoTokenizer.from_pretrained(tok_path)
    tok.model_max_length = a.ctx
    train_data = encode_file(tok, Path(a.data) / "train.txt")
    val_data = encode_file(tok, Path(a.data) / "val.txt")
    print(f"tokenizer {tok_path}: train {len(train_data):,} tokens / val {len(val_data):,} tokens")

    # ---- model ----
    config = LlamaConfig(
        vocab_size=len(tok),
        hidden_size=a.d,
        intermediate_size=a.ffn,
        num_hidden_layers=a.layers,
        num_attention_heads=a.heads,
        num_key_value_heads=a.kv_heads,
        max_position_embeddings=a.ctx,
        rms_norm_eps=1e-6,
        rope_theta=10_000.0,
        initializer_range=0.02,
        tie_word_embeddings=True,
        bos_token_id=None,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    model = LlamaForCausalLM(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())  # tied weights counted once
    print(f"{n_params:,} parameters")

    # No weight decay on norms (1-D params); decay on matrices and embeddings.
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": [p for p in params if p.dim() >= 2], "weight_decay": a.weight_decay},
              {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.95))

    def lr_at(step):  # linear warmup, then cosine decay to min_lr
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        progress = (step - a.warmup) / max(1, a.steps - a.warmup)
        return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * progress))

    # ---- training ----
    gen = torch.Generator().manual_seed(a.seed)
    curve = []
    Path("results").mkdir(exist_ok=True)
    log = open("results/train_log.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["step", "train_loss", "val_loss", "perplexity", "lr", "seconds"])
    t0, train_loss = time.time(), float("nan")
    model.train()
    for step in range(a.steps + 1):
        if step % a.eval_every == 0 or step == a.steps:
            vl = evaluate(model, val_data, a.ctx, a.batch, device, amp, a.eval_batches)
            row = {"step": step, "val_loss": round(vl, 4), "perplexity": round(math.exp(vl), 2)}
            curve.append(row)
            writer.writerow([step, round(train_loss, 4), row["val_loss"], row["perplexity"],
                             f"{lr_at(step):.2e}", round(time.time() - t0)])
            log.flush()
            print(f"step {step:5d} | train {train_loss:.3f} | val {vl:.3f} | ppl {math.exp(vl):9.1f} | {time.time() - t0:5.0f}s")
        if step == a.steps:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, y = get_batch(train_data, a.batch, a.ctx, gen, device)
        with amp():
            logits = model(input_ids=x).logits
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        train_loss = loss.item()
    log.close()
    train_seconds = time.time() - t0

    # ---- final evaluation on the whole held-out set ----
    final = evaluate(model, val_data, a.ctx, a.batch, device, amp)
    print(f"final held-out loss {final:.4f}  perplexity {math.exp(final):.2f}")

    # ---- samples + failure probes ----
    set_seed(a.seed)
    samples = [{"prompt": pr, "text": generate(model, tok, pr, device)} for pr in PROMPTS]
    greedy = generate(model, tok, "Suomi on", device, sample=False, n=80)
    fact = next(s["text"] for s in samples if s["prompt"] == FACT_PROMPT)
    for s in samples:
        print(f"\n[{s['prompt']}] {s['text']}")
    print(f"\n[greedy] {greedy}")

    # ---- save ----
    out = Path(a.out)
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)  # model repo is self-contained

    tokens_seen = a.steps * a.batch * a.ctx
    result = {
        "tokenizer": tok_path,
        "seed": a.seed,
        "device": device_name,
        "bf16": use_bf16,
        "parameters": n_params,
        "model": {"vocab_size": len(tok), "context_length": a.ctx, "hidden_size": a.d,
                  "layers": a.layers, "heads": a.heads, "kv_heads": a.kv_heads, "ffn_hidden": a.ffn},
        "training": {"steps": a.steps, "batch": a.batch, "lr": a.lr, "min_lr": a.min_lr,
                     "warmup": a.warmup, "weight_decay": a.weight_decay, "betas": [0.9, 0.95],
                     "grad_clip": 1.0, "tokens_seen": tokens_seen,
                     "train_tokens": len(train_data), "val_tokens": len(val_data),
                     "epochs": round(tokens_seen / len(train_data), 2),
                     "seconds": round(train_seconds), "gpu_hours": round(train_seconds / 3600, 3)},
        "curve": curve,
        "final": {"val_loss": round(final, 4), "perplexity": round(math.exp(final), 2)},
        "samples": samples,
        "failures": {
            "fact_prompt": FACT_PROMPT, "fact_expected": FACT_ANSWER, "fact_output": fact,
            "fact_correct": FACT_ANSWER.lower() in fact[len(FACT_PROMPT):].lower(),
            "greedy_prompt": "Suomi on", "greedy_output": greedy,
            "greedy_repeated_trigrams_pct": repeated_trigram_pct(greedy),
        },
    }
    Path("results/model.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nsaved model to {out}/ and results to results/model.json")


if __name__ == "__main__":
    main()
