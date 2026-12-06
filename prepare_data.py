"""Step 1 - Data: download a sample of Finnish Wikipedia and split it into train / validation text.

Runs on a CPU node (LUMI-C `small` partition) or a laptop.

Outputs
    data/train.txt            one cleaned article per line
    data/val.txt              held-out articles (never seen by tokenizers or model training)
    results/data_stats.json   sizes, used by push_to_hub.py for the model cards
"""
import argparse
import json
import random
import re
from pathlib import Path

from datasets import load_dataset

DATASET = "wikimedia/wikipedia"


def clean(text: str) -> str:
    """Collapse newlines and repeated whitespace into single spaces."""
    return re.sub(r"\s+", " ", text).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--articles", type=int, default=20_000, help="number of articles to keep")
    p.add_argument("--min-chars", type=int, default=200, help="drop articles shorter than this")
    p.add_argument("--val-frac", type=float, default=0.05, help="fraction of articles held out")
    p.add_argument("--seed", type=int, default=0, help="seed for the train/validation split")
    p.add_argument("--config", default="20231101.fi", help="Wikipedia dump config on Hugging Face")
    p.add_argument("--out", default="data")
    a = p.parse_args()

    # Streaming: only the articles we need are downloaded, not the whole dump.
    ds = load_dataset(DATASET, a.config, split="train", streaming=True)
    articles, skipped = [], 0
    for row in ds:
        text = clean(row["text"])
        if len(text) < a.min_chars:
            skipped += 1
            continue
        articles.append(text)
        if len(articles) >= a.articles:
            break
    print(f"kept {len(articles):,} articles, skipped {skipped:,} short ones")

    # Split by article (not by token) so no article appears in both sets.
    order = list(range(len(articles)))
    random.Random(a.seed).shuffle(order)
    n_val = max(1, round(len(articles) * a.val_frac))
    val_idx = set(order[:n_val])
    train = [t for i, t in enumerate(articles) if i not in val_idx]
    val = [t for i, t in enumerate(articles) if i in val_idx]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
    (out / "val.txt").write_text("\n".join(val) + "\n", encoding="utf-8")

    def size(lines):
        return {"articles": len(lines),
                "characters": sum(len(t) for t in lines),
                "words": sum(len(t.split()) for t in lines)}

    stats = {
        "dataset": DATASET,
        "config": a.config,
        "license": "CC BY-SA 4.0",
        "articles_requested": a.articles,
        "min_chars": a.min_chars,
        "skipped_short": skipped,
        "val_frac": a.val_frac,
        "seed": a.seed,
        "train": size(train),
        "val": size(val),
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/data_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
