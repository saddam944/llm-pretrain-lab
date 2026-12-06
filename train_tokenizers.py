"""Step 2 - Tokenizers: train byte-level BPE and Unigram on the same text and compare them.

Runs on a CPU node (LUMI-C `small` partition) or a laptop.

Compared on the held-out text (data/val.txt):
    * average tokens per word
    * unknown-token rate
    * exact round trip: decode(encode(x)) == x
    * how Finnish case endings and compounds are split

Outputs
    tokenizers/bpe/, tokenizers/unigram/   each loads with AutoTokenizer.from_pretrained(path)
    results/tokenizers.json                all numbers + the chosen ("best") tokenizer
    results/tokenizers.md                  the same as Markdown tables, ready for the README
"""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

# Finnish words with case endings and compounds: (word, English meaning)
WORDS = [
    ("talo", "house"),
    ("talossa", "in the house (inessive)"),
    ("taloissakin", "also in the houses"),
    ("kirjastossa", "in the library"),
    ("rautatieasema", "railway station (compound)"),
    ("epäjärjestelmällisyys", "unsystematicness"),
]

# Inputs that often break tokenizers: emoji, rare letters, repeated spaces, rare script.
PROBES = [
    "Hyvää huomenta! 🙂",
    "Ångström ja ŋ-äänne",
    "Kalle  ja   Ville",
    "Σωκράτης oli filosofi.",
]


def build_bpe(vocab):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab,
        min_frequency=2,
        special_tokens=["<eos>", "<pad>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # all 256 bytes -> never unknown
        show_progress=False,
    )
    return tok, trainer, {"eos_token": "<eos>", "pad_token": "<pad>"}


def build_unigram(vocab):
    tok = Tokenizer(models.Unigram())
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
    tok.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always")
    trainer = trainers.UnigramTrainer(
        vocab_size=vocab,
        special_tokens=["<eos>", "<pad>", "<unk>"],
        unk_token="<unk>",
        show_progress=False,
    )
    return tok, trainer, {"eos_token": "<eos>", "pad_token": "<pad>", "unk_token": "<unk>"}


BUILDERS = {"bpe": build_bpe, "unigram": build_unigram}


def pieces(tok, word, name):
    """How a word is split when it appears mid-sentence (i.e. after a space)."""
    text = " " + word if name == "bpe" else word  # Metaspace already prepends ▁ itself
    ids = tok.encode(text).ids
    return [tok.decode([i]).strip() or tok.id_to_token(i) for i in ids]


def evaluate(tok, lines, unk_id):
    encs = tok.encode_batch(lines)
    n_tokens = sum(len(e.ids) for e in encs)
    n_words = sum(len(line.split()) for line in lines)
    n_unk = sum(e.ids.count(unk_id) for e in encs) if unk_id is not None else 0
    exact = sum(tok.decode(e.ids, skip_special_tokens=False) == line for e, line in zip(encs, lines))
    return {
        "tokens": n_tokens,
        "words": n_words,
        "tokens_per_word": round(n_tokens / n_words, 3),
        "unk_tokens": n_unk,
        "unk_rate_pct": round(100 * n_unk / n_tokens, 4),
        "roundtrip_exact_pct": round(100 * exact / len(lines), 2),
    }


def probe(tok, text, unk_id):
    ids = tok.encode(text).ids
    back = tok.decode(ids, skip_special_tokens=False)
    return {"input": text, "decoded": back, "exact": back == text,
            "unk": ids.count(unk_id) if unk_id is not None else 0,
            "n_tokens": len(ids)}


def choose_best(metrics):
    """Prefer lossless tokenizers with no unknown tokens; break ties by fewer tokens per word."""
    def key(name):
        m = metrics[name]
        lossless = m["unk_tokens"] == 0 and m["roundtrip_exact_pct"] >= 99.9
        return (not lossless, m["tokens_per_word"])
    return min(metrics, key=key)


def markdown(res):
    names = list(res["metrics"])
    head = "| Metric | " + " | ".join(n.upper() if n == "bpe" else n.capitalize() for n in names) + " |"
    sep = "|---" * (len(names) + 1) + "|"
    rows = [
        ("Average tokens per word", "tokens_per_word", ""),
        ("Unknown-token rate", "unk_rate_pct", " %"),
        ("Exact round trip (lines)", "roundtrip_exact_pct", " %"),
    ]
    out = ["### Comparison on held-out text", "", head, sep]
    for label, k, unit in rows:
        out.append(f"| {label} | " + " | ".join(f"{res['metrics'][n][k]}{unit}" for n in names) + " |")
    out += ["", "### Word splits", "", "| Word | Meaning | " + " | ".join(names) + " |", "|---|---" + "|---" * len(names) + "|"]
    for w in res["words"]:
        out.append(f"| {w['word']} | {w['meaning']} | " + " | ".join(" + ".join(w[n]) for n in names) + " |")
    out += ["", "### Probes (possible failure examples)", "", "| Tokenizer | Input | Decoded | Exact | <unk> |", "|---|---|---|---|---|"]
    for n in names:
        for pr in res["probes"][n]:
            out.append(f"| {n} | `{pr['input']}` | `{pr['decoded']}` | {'yes' if pr['exact'] else '**no**'} | {pr['unk']} |")
    out += ["", f"**Chosen tokenizer:** {res['best']}"]
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data")
    p.add_argument("--vocab", type=int, default=16_000)
    p.add_argument("--ctx", type=int, default=256, help="model context length, stored as model_max_length")
    p.add_argument("--seed", type=int, default=0, help="recorded for the model card (training is deterministic)")
    p.add_argument("--out", default="tokenizers")
    a = p.parse_args()

    train_path = Path(a.data) / "train.txt"
    val_lines = (Path(a.data) / "val.txt").read_text(encoding="utf-8").splitlines()

    res = {"vocab_size": a.vocab, "seed": a.seed, "metrics": {}, "probes": {}, "words": [], "settings": {}}
    trained = {}
    for name, build in BUILDERS.items():
        print(f"training {name} (vocab {a.vocab:,}) ...")
        tok, trainer, specials = build(a.vocab)
        tok.train([str(train_path)], trainer)
        trained[name] = tok
        unk_id = tok.token_to_id("<unk>") if "unk_token" in specials else None

        res["metrics"][name] = evaluate(tok, val_lines, unk_id)
        res["probes"][name] = [probe(tok, t, unk_id) for t in PROBES]
        res["settings"][name] = {"special_tokens": list(specials.values()),
                                 "actual_vocab_size": tok.get_vocab_size()}
        print(name, res["metrics"][name])

        # Wrap for transformers so it loads with AutoTokenizer.from_pretrained(...)
        hf = PreTrainedTokenizerFast(
            tokenizer_object=tok,
            model_max_length=a.ctx,
            clean_up_tokenization_spaces=False,       # keep decoding exact
            model_input_names=["input_ids", "attention_mask"],  # Llama has no token_type_ids
            **specials,
        )
        hf.save_pretrained(Path(a.out) / name)

    for word, meaning in WORDS:
        res["words"].append({"word": word, "meaning": meaning,
                             **{n: pieces(t, word, n) for n, t in trained.items()}})

    res["best"] = choose_best(res["metrics"])
    Path("results").mkdir(exist_ok=True)
    Path("results/tokenizers.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    md = markdown(res)
    Path("results/tokenizers.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
