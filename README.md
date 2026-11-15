# Pretraining a tiny LLM from scratch

A ~1.2M-parameter Llama-style decoder (RMSNorm, GQA + RoPE, SwiGLU, residuals, tied LM head) trained on TinyStories with next-token cross-entropy. Runs on a laptop CPU in about 2.5 minutes.

```bash
uv venv && uv pip install -r requirements.txt   # or: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python pretrain_tiny_llama.py
```
