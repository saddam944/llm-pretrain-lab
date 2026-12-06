# 🇫🇮 Tiny Finnish LLM: Pretraining from Scratch on LUMI

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ROCm%20%7C%20CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-Llama-FFD21E)](https://huggingface.co/docs/transformers)
[![LUMI](https://img.shields.io/badge/Trained%20on-LUMI%20MI250X-0B5394)](https://www.lumi-supercomputer.eu/)
[![Data: CC BY-SA 4.0](https://img.shields.io/badge/Data-CC%20BY--SA%204.0-lightgrey)](https://creativecommons.org/licenses/by-sa/4.0/)

This repository builds a complete Finnish language-modelling pipeline from scratch:

1. Collect and clean **20,000 Finnish Wikipedia articles**.
2. Train two tokenizers, **byte-level BPE** and **Unigram**, and compare them on Finnish case endings and compounds.
3. Pre-train a **~15.6M-parameter Llama-style model** with the better tokenizer, on one AMD MI250X GPU on the [LUMI supercomputer](https://www.lumi-supercomputer.eu/).
4. Publish the tokenizer and model on Hugging Face, each with a model card.

The pipeline is small enough to also run on a laptop or Google Colab.

| | Link |
|---|---|
| 🤗 Tokenizer | [`YOUR_HF_USERNAME/finnish-tiny-tokenizer`](https://huggingface.co/YOUR_HF_USERNAME/finnish-tiny-tokenizer) |
| 🤗 Model | [`YOUR_HF_USERNAME/finnish-tiny-gpt`](https://huggingface.co/YOUR_HF_USERNAME/finnish-tiny-gpt) |

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

tok   = AutoTokenizer.from_pretrained("YOUR_HF_USERNAME/finnish-tiny-tokenizer")
model = AutoModelForCausalLM.from_pretrained("YOUR_HF_USERNAME/finnish-tiny-gpt")

ids = tok("Suomi on", return_tensors="pt")
print(tok.decode(model.generate(**ids, max_new_tokens=40, do_sample=True)[0]))
```

---

## Contents

- [Pipeline](#pipeline)
- [Results](#results)
- [Quick start (laptop)](#quick-start-laptop)
- [Running on LUMI](#running-on-lumi)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Data and license](#data-and-license)
- [Limitations](#limitations)
- [Acknowledgements](#acknowledgements)

---

## Pipeline

```mermaid
flowchart LR
    A["Finnish Wikipedia<br/>20,000 articles"] --> B["prepare_data.py<br/>clean + 95/5 split"]
    B --> C["train_tokenizers.py<br/>BPE vs Unigram"]
    C -->|best tokenizer| D["pretrain_tiny_llama.py<br/>Llama-style model, GPU"]
    D --> E["push_to_hub.py<br/>model cards + upload"]
    E --> F["🤗 Hugging Face"]

    subgraph "LUMI-C (CPU)"
      B
      C
    end
    subgraph "LUMI-G (GPU)"
      D
    end
```

| Step | Script | Runs on | Output |
|---|---|---|---|
| 1. Data | `prepare_data.py` | CPU | `data/train.txt`, `data/val.txt` |
| 2. Tokenizers | `train_tokenizers.py` | CPU | `tokenizers/bpe/`, `tokenizers/unigram/`, comparison tables |
| 3. Model | `pretrain_tiny_llama.py` | GPU | `checkpoints/finnish-tiny-gpt/`, loss curve, samples |
| 4. Release | `push_to_hub.py` | Login node | Two Hugging Face repos with model cards |

All numbers are written to `results/`. `push_to_hub.py` builds the model cards from those files, so the cards never need to be edited by hand.

---

## Results

> [!NOTE]
> Fill in the `TODO` values from `results/` after your training run.

### Tokenizers (held-out text, vocabulary size 16,000)

| Metric | Byte-level BPE | Unigram |
|---|---|---|
| Average tokens per word | TODO | TODO |
| Unknown-token rate | TODO | TODO |
| Exact round trip (`decode(encode(x)) == x`) | TODO | TODO |

| Word | Meaning | BPE | Unigram |
|---|---|---|---|
| talo | house | TODO | TODO |
| talossa | in the house | TODO | TODO |
| taloissakin | also in the houses | TODO | TODO |
| kirjastossa | in the library | TODO | TODO |
| rautatieasema | railway station (compound) | TODO | TODO |
| epäjärjestelmällisyys | unsystematicness | TODO | TODO |

**Chosen tokenizer:** TODO. The rule used: prefer a lossless tokenizer with no unknown tokens, then the one with the fewest tokens per word.

### Model (held-out Wikipedia articles)

| Step | Validation loss | Perplexity |
|---|---|---|
| 0 | TODO | TODO (≈ 16,000 for a random model) |
| 1,000 | TODO | TODO |
| 2,000 | TODO | TODO |
| 3,000 | **TODO** | **TODO** |

Training took TODO minutes on one MI250X GCD.

**Sample** (prompt `Suomi on`, temperature 0.8):

```text
TODO
```

---

## Quick start (laptop)

A smoke test checks that everything works before you spend GPU hours. It takes a few minutes on a CPU, and the results are meaningless.

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/llm-pretrain-lab.git
cd llm-pretrain-lab
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python prepare_data.py --articles 300
python train_tokenizers.py --vocab 2000
python pretrain_tiny_llama.py --steps 20 --d 64 --layers 2 --heads 4 --kv-heads 2 --ffn 128 --batch 8
python push_to_hub.py --user test --dry-run     # writes model cards to staging/ without uploading
```

Delete `data/`, `tokenizers/`, `checkpoints/`, `results/` and `staging/` afterwards.

The full run with default settings also works on a free Colab GPU:

```bash
python prepare_data.py && python train_tokenizers.py && python pretrain_tiny_llama.py
```

---

## Running on LUMI

There are two ways to run on LUMI:
- **Option A, batch jobs:** submit and walk away. GPU hours are spent only during training.
- **Option B, JupyterLab:** watch everything run in your browser. GPU hours are spent for as long as the session is open.

Both use the `pytorch` / `lumi-multitorch` environment, which already contains PyTorch built for AMD GPUs.

> [!WARNING]
> Never `pip install torch` into a plain virtual environment on LUMI. That installs the NVIDIA build, which can't use the AMD GPUs. If you need extra packages, create the environment with `python -m venv --system-site-packages`.

### Compute budget

| Resource | Planned | What it is spent on |
|---|---|---|
| GPU hours | ≤ 3 h | Training (1 MI250X GCD, `small-g`, 1 h limit per job) |
| CPU core hours | ≤ 3 h | Data and tokenizers (4 cores × ≤ 40 min, 2 GB per core) |
| Storage | ≤ 5 TiB h | About 5 GB in `/scratch` for about a week |

Check your remaining hours with `lumi-allocations`.

### Option A: batch jobs (recommended)

```bash
ssh YOUR_LUMI_USER@lumi.csc.fi
cd /scratch/project_465XXXXXX/$USER
git clone https://github.com/YOUR_GITHUB_USERNAME/llm-pretrain-lab.git && cd llm-pretrain-lab

# 1. Set your project ID in the job scripts
sed -i "s/project_TODO/project_465XXXXXX/g" slurm/*.sh
mkdir -p logs

# 2. Check the environment (install missing packages only if needed)
module use /appl/local/csc/modulefiles && module load pytorch
python -c "import torch, transformers, tokenizers, datasets; print(tokenizers.__version__)"

# 3. CPU job (data + tokenizers), then GPU job (training) only if the first succeeds
jid=$(sbatch --parsable slurm/prepare_cpu.sh)
sbatch --dependency=afterok:$jid slurm/train_gpu.sh

# 4. Watch progress
squeue --me
tail -f logs/train_*.out
```

### Option B: JupyterLab in the browser

1. Open **https://www.lumi.csc.fi**, log in, and start the **Jupyter** app with these settings:

   | Field | Value |
   |---|---|
   | Partition | `small-g` |
   | CPU cores / Memory | `7` / `60` GiB |
   | GPUs | `1` |
   | Time | `1:30:00` |
   | Working directory | `/scratch/$PROJECT` |
   | Python | `lumi-multitorch` |

2. In JupyterLab, go to **File → New → Terminal** and run:

   ```bash
   cd /scratch/project_465XXXXXX/$USER
   git clone https://github.com/YOUR_GITHUB_USERNAME/llm-pretrain-lab.git && cd llm-pretrain-lab
   mkdir -p logs
   export HF_HOME=/scratch/project_465XXXXXX/$USER/hf_cache

   nohup bash -c "
     python prepare_data.py --articles 20000 --seed 0 &&
     python train_tokenizers.py --vocab 16000 --seed 0 &&
     python pretrain_tiny_llama.py --device cuda --tokenizer auto --steps 3000 --seed 0
   " > logs/run.log 2>&1 &
   tail -f logs/run.log
   ```

3. When training is done, go to **My Interactive Sessions → Delete** to stop billing.

### Publish to Hugging Face

Run this on a login node or in the JupyterLab terminal, using a token with **write** access:

```bash
huggingface-cli login
python push_to_hub.py --user YOUR_HF_USERNAME --dry-run   # review staging/*/README.md
python push_to_hub.py --user YOUR_HF_USERNAME --verify    # upload, then load both back from the Hub
```

<details>
<summary><b>Troubleshooting</b></summary>

| Problem | Fix |
|---|---|
| `Invalid account or account/partition combination` | Wrong project ID. Check it with `lumi-workspaces`. |
| `device: cpu` in the training log | The job is not on `small-g` with 1 GPU. |
| `Metaspace ... unexpected keyword 'prepend_scheme'` | `pip install --user "tokenizers>=0.19"` |
| GPU out of memory | Add `--batch 32` to the training command. |
| `DependencyNeverSatisfied` | The CPU job failed. Read `logs/prepare_*.out`, fix it, and submit both jobs again. |
| Upload fails with 401 or 403 | Create a Hugging Face token with write access and run `huggingface-cli login` again. |

</details>

---

## Configuration

### Model

The model is `transformers`' `LlamaForCausalLM`, created from a config with random weights and trained with a plain PyTorch loop.

| Setting | Value |
|---|---|
| Architecture | RMSNorm, grouped-query attention + RoPE, SwiGLU, pre-norm, tied embeddings |
| Parameters | **15,586,176** (embeddings 6.1M + 6 layers × 1.57M) |
| Vocabulary / context length | 16,000 / 256 tokens |
| Hidden size / layers | 384 / 6 |
| Attention heads / KV heads | 6 / 2 |
| FFN hidden size | 1,024 |

### Training

| Setting | Value |
|---|---|
| Optimizer | AdamW, β = (0.9, 0.95), weight decay 0.1, gradient clipping 1.0 |
| Learning rate | 1e-3, 200-step warmup, cosine decay to 1e-4 |
| Batch | 64 × 256 = 16,384 tokens per step |
| Steps | 3,000 (~49M tokens) |
| Precision | bfloat16 autocast on GPU |
| Seed | 0 |

Every setting is a command-line option. Run `python pretrain_tiny_llama.py --help` to see them all.

---

## Project structure

```text
llm-pretrain-lab/
├── prepare_data.py          # Step 1: download, clean and split Finnish Wikipedia
├── train_tokenizers.py      # Step 2: train BPE + Unigram, compare, pick the best
├── pretrain_tiny_llama.py   # Step 3: train the Llama-style model, evaluate, sample
├── push_to_hub.py           # Step 4: write model cards, upload to Hugging Face
├── slurm/
│   ├── prepare_cpu.sh       # LUMI-C job for steps 1–2
│   └── train_gpu.sh         # LUMI-G job for step 3
├── results/                 # generated numbers: data_stats, tokenizers, model, train_log
├── requirements.txt
└── README.md
```

Generated folders that git ignores: `data/`, `tokenizers/`, `checkpoints/`, `staging/` and `logs/`.

---

## Data and license

| | |
|---|---|
| Source | Finnish Wikipedia, [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia), config `20231101.fi` |
| Sample | First 20,000 articles with at least 200 characters |
| Split | 95 % train / 5 % held out, by article (seed 0) |
| Data license | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |

The data is encyclopedia text only: no social media and no personal data.

- **Code:** MIT.
- **Tokenizer and model weights:** derived from Wikipedia, so they are released under **CC BY-SA 4.0**.

---

## Limitations

- **Small model.** At ~15.6M parameters and ~49M training tokens, the model learns Finnish word forms and short phrases, not reliable facts.
- **Factual prompts fail.** For example, `Suomen pääkaupunki on` ("The capital of Finland is") usually doesn't continue with *Helsinki*.
- **Repetition.** Greedy decoding tends to repeat itself. `results/model.json` reports the share of repeated word 3-grams.
- **Statistical splits.** Tokenizer splits don't follow Finnish morphemes; for example, *taloissakin* is not split as `talo + i + ssa + kin`.
- **Wikipedia style only.** Informal Finnish and dialects are handled poorly.
- **For learning only.** Not intended for real-world use.

---

## Acknowledgements

Computing resources were provided by the **LUMI supercomputer**, owned by the EuroHPC Joint Undertaking and hosted by CSC (Finland) and the LUMI consortium.
