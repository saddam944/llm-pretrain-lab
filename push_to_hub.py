"""Step 4 - Release: write the model cards from results/*.json and upload to Hugging Face.

Run on a LUMI login node (or anywhere with internet) after `huggingface-cli login`.

    python push_to_hub.py --user YOUR_HF_USERNAME --dry-run   # only write cards to staging/ for review
    python push_to_hub.py --user YOUR_HF_USERNAME             # upload both repos
    python push_to_hub.py --user YOUR_HF_USERNAME --verify    # upload, then load both back from the Hub

Each repo gets its own README.md (model card) covering data + license, training settings,
results and limitations with failure examples.
"""
import argparse
import json
import shutil
from pathlib import Path

DATA_URL = "https://huggingface.co/datasets/wikimedia/wikipedia"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"


def load(name):
    return json.loads(Path(f"results/{name}.json").read_text(encoding="utf-8"))


def data_section(d):
    return f"""## Data

| | |
|---|---|
| Source | Finnish Wikipedia, [`{d['dataset']}`]({DATA_URL}), config `{d['config']}` |
| License | [CC BY-SA 4.0]({LICENSE_URL}) |
| Sample | First {d['articles_requested']:,} articles with at least {d['min_chars']} characters |
| Cleaning | Newlines and repeated whitespace collapsed to single spaces |
| Split | {100 - 100 * d['val_frac']:.0f} % train / {100 * d['val_frac']:.0f} % held out, split by article (seed {d['seed']}) |
| Train size | {d['train']['articles']:,} articles, {d['train']['words']:,} words, {d['train']['characters']:,} characters |
| Held-out size | {d['val']['articles']:,} articles, {d['val']['words']:,} words |

Encyclopedia text only: no social media and no scraped personal data.
"""


def tokenizer_card(user, repo, d, t):
    best = t["best"]
    m = t["metrics"]
    names = list(m)
    comp = "\n".join(
        f"| {label} | " + " | ".join(f"{m[n][k]}{unit}" for n in names) + " |"
        for label, k, unit in [("Average tokens per word", "tokens_per_word", ""),
                               ("Unknown-token rate", "unk_rate_pct", " %"),
                               ("Exact round trip (lines)", "roundtrip_exact_pct", " %")])
    splits = "\n".join(f"| {w['word']} | {w['meaning']} | " + " | ".join("`" + " + ".join(w[n]) + "`" for n in names) + " |"
                       for w in t["words"])
    fails = [(n, p) for n in names for p in t["probes"][n] if not p["exact"] or p["unk"]]
    fail_rows = "\n".join(f"| {n} | `{p['input']}` | `{p['decoded']}` | {p['unk']} |" for n, p in fails) \
        or "| – | (no probe failed) | | |"
    tw = next(w for w in t["words"] if w["word"] == "taloissakin")
    return f"""---
language: fi
license: cc-by-sa-4.0
datasets:
- wikimedia/wikipedia
tags:
- tokenizer
- finnish
- {best}
---

# Finnish tiny tokenizer ({best.upper() if best == 'bpe' else best.capitalize()})

A {t['settings'][best]['actual_vocab_size']:,}-token **{best}** tokenizer trained on a Finnish Wikipedia sample.
It was chosen from two candidates (byte-level BPE and Unigram) trained on the same text.

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("{user}/{repo}")
```

{data_section(d)}
## Training settings

| Setting | Value |
|---|---|
| Library | Hugging Face `tokenizers` |
| Algorithm | {best} |
| Vocabulary size | {t['vocab_size']:,} |
| Special tokens | {', '.join('`' + s + '`' for s in t['settings'][best]['special_tokens'])} |
| Random seed | {t['seed']} (training is deterministic) |

## Results (held-out text)

| Metric | {' | '.join(names)} |
|---|{'---|' * len(names)}
{comp}

| Word | Meaning | {' | '.join(names)} |
|---|---|{'---|' * len(names)}
{splits}

**Why {best}:** it encodes the text without unknown tokens, decodes it back exactly,
and uses the fewest tokens per word among the lossless candidates.

## Limitations

- Splits are statistical, not linguistic: `taloissakin` becomes `{' + '.join(tw[best])}`, which does not
  line up with the morphemes `talo + i + ssa + kin`.
- Trained only on Wikipedia, so informal Finnish, dialects and other languages are split into many short pieces.

### Failure examples (probe inputs that do not survive encode → decode)

| Tokenizer | Input | Decoded | `<unk>` tokens |
|---|---|---|---|
{fail_rows}
"""


def model_card(user, repo, tok_repo, d, t, r):
    mm, tr, f = r["model"], r["training"], r["failures"]
    curve = "\n".join(f"| {c['step']:,} | {c['val_loss']} | {c['perplexity']} |" for c in r["curve"])
    samples = "\n\n".join(f"**{s['prompt']}** →\n```\n{s['text']}\n```" for s in r["samples"])
    fact_note = ("The model happened to name Helsinki here, but this is not reliable across samples."
                 if f["fact_correct"] else "The model does not produce the correct answer (Helsinki).")
    return f"""---
language: fi
license: cc-by-sa-4.0
datasets:
- wikimedia/wikipedia
library_name: transformers
pipeline_tag: text-generation
tags:
- llama
- finnish
- tiny
---

# Finnish tiny GPT

A ~{r['parameters'] / 1e6:.1f}M-parameter Llama-style language model trained **from scratch** on a Finnish
Wikipedia sample, for learning purposes. Tokenizer: [`{user}/{tok_repo}`](https://huggingface.co/{user}/{tok_repo}).

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("{user}/{repo}")
model = AutoModelForCausalLM.from_pretrained("{user}/{repo}")
ids = tok("Suomi on", return_tensors="pt")
print(tok.decode(model.generate(**ids, max_new_tokens=40, do_sample=True)[0]))
```

{data_section(d)}
## Training settings

| Setting | Value |
|---|---|
| Architecture | `LlamaForCausalLM`: RMSNorm, GQA + RoPE, SwiGLU, tied embeddings |
| Parameters | {r['parameters']:,} |
| Tokenizer / vocabulary size | {t['best']} / {mm['vocab_size']:,} |
| Context length | {mm['context_length']} tokens |
| Hidden size / layers | {mm['hidden_size']} / {mm['layers']} |
| Attention heads / KV heads | {mm['heads']} / {mm['kv_heads']} |
| FFN hidden size | {mm['ffn_hidden']} |
| Optimizer | AdamW, betas {tuple(tr['betas'])}, weight decay {tr['weight_decay']}, grad clip {tr['grad_clip']} |
| Learning rate | {tr['lr']}, {tr['warmup']}-step warmup, cosine decay to {tr['min_lr']} |
| Batch | {tr['batch']} × {mm['context_length']} tokens |
| Steps | {tr['steps']:,} ({tr['tokens_seen']:,} tokens ≈ {tr['epochs']} passes over {tr['train_tokens']:,} training tokens) |
| Precision | {'bfloat16 autocast' if r['bf16'] else 'float32'} |
| Random seed | {r['seed']} |
| Hardware | {r['device']} (LUMI supercomputer), {tr['seconds'] / 60:.1f} min |

## Results (held-out Wikipedia articles)

**Final validation loss {r['final']['val_loss']}, perplexity {r['final']['perplexity']}** (full held-out set, {tr['val_tokens']:,} tokens).

| Step | Validation loss | Perplexity |
|---|---|---|
{curve}

A random model starts near perplexity {mm['vocab_size']:,} (the vocabulary size).

### Samples (temperature 0.8, top-k 50)

{samples}

## Limitations

- Very small model and dataset: it learns Finnish word forms and short phrases, not facts.
- Wikipedia style only; informal Finnish and dialects are out of distribution.
- Output may be wrong, repetitive or reflect biases in Wikipedia. Not for real-world use.

### Failure examples

1. **Facts.** Prompt `{f['fact_prompt']}` (expected: {f['fact_expected']}):
   ```
   {f['fact_output']}
   ```
   {fact_note}
2. **Repetition with greedy decoding.** Prompt `{f['greedy_prompt']}`, {f['greedy_repeated_trigrams_pct']} % of word 3-grams are repeats:
   ```
   {f['greedy_output']}
   ```

## Acknowledgements

Trained on the LUMI supercomputer, owned by the EuroHPC Joint Undertaking and hosted by CSC (Finland) and the LUMI consortium.
"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--user", required=True, help="your Hugging Face username or organisation")
    p.add_argument("--tokenizer-repo", default="finnish-tiny-tokenizer")
    p.add_argument("--model-repo", default="finnish-tiny-gpt")
    p.add_argument("--model-dir", default="checkpoints/finnish-tiny-gpt")
    p.add_argument("--private", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="write cards to staging/ but do not upload")
    p.add_argument("--verify", action="store_true", help="after upload, load both repos back from the Hub")
    a = p.parse_args()

    d, t, r = load("data_stats"), load("tokenizers"), load("model")
    staging = Path("staging")
    tok_dir, model_dir = staging / a.tokenizer_repo, staging / a.model_repo
    shutil.rmtree(staging, ignore_errors=True)
    shutil.copytree(f"tokenizers/{t['best']}", tok_dir)
    shutil.copytree(a.model_dir, model_dir)
    (tok_dir / "README.md").write_text(tokenizer_card(a.user, a.tokenizer_repo, d, t), encoding="utf-8")
    (model_dir / "README.md").write_text(model_card(a.user, a.model_repo, a.tokenizer_repo, d, t, r), encoding="utf-8")
    print(f"cards written: {tok_dir}/README.md, {model_dir}/README.md")
    if a.dry_run:
        return

    from huggingface_hub import HfApi
    api = HfApi()
    for folder, name in [(tok_dir, a.tokenizer_repo), (model_dir, a.model_repo)]:
        repo_id = f"{a.user}/{name}"
        api.create_repo(repo_id, exist_ok=True, private=a.private)
        api.upload_folder(repo_id=repo_id, folder_path=str(folder), commit_message="Upload from LUMI training run")
        print(f"uploaded https://huggingface.co/{repo_id}")

    if a.verify:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(f"{a.user}/{a.tokenizer_repo}")
        model = AutoModelForCausalLM.from_pretrained(f"{a.user}/{a.model_repo}")
        print("verified:", tok.tokenize("taloissakin"), f"{model.num_parameters():,} params")


if __name__ == "__main__":
    main()
