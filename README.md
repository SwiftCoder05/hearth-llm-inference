# Hearth

Local LLM inference on a Mac, built around four things:

| Feature | What it does | Code |
|---|---|---|
| Model router | Short factual questions go to TinyLlama, the rest to Phi-3 | `router.py` |
| Speculative decoding | Prompt lookup: guesses tokens from text already seen, verifies them in one pass | `model.py` |
| Quantization | Compresses GGUF models to smaller formats | `quantize.py` |
| Benchmarks | Accuracy, speed, first-token time and memory for every model | `bench.py` |

It also streams replies, remembers the conversation, caches repeated questions and has a live dashboard.

## Run

Needs an Apple Silicon Mac and [uv](https://docs.astral.sh/uv/).

```bash
./run.sh
```

The first run installs packages and downloads two models (about 3 GB). Then open http://127.0.0.1:8000.

## Benchmark

Stop the app first, then:

```bash
.venv/bin/python models.py --all   # adds a smaller Phi-3 (Q2_K) to compare
.venv/bin/python bench.py
```

Results are saved to `results/benchmark.json` and shown on the Benchmarks page. The questions are in `tasks.jsonl`.

## Lab: written from scratch in PyTorch

| File | What it implements |
|---|---|
| `specdec.py` | Speculative decoding with a draft model: draft k tokens, verify in one pass, accept with probability min(1, p/q), else resample from max(0, p-q) |
| `quant.py` | INT8 and INT4 weight quantization: per-group scales, 4-bit packing, a quantized linear layer, and an evaluation against 16-bit |

```bash
VIRTUAL_ENV=.venv uv pip install -r requirements-lab.txt
.venv/bin/python specdec.py   # downloads about 3.5 GB the first time
.venv/bin/python quant.py
```

Stop the app first and run one at a time. PyTorch and Transformers load the models and run
the forward passes; the algorithms are in these two files. The chat app uses llama.cpp, not these.

## Quantize a GGUF file

```bash
.venv/bin/python quantize.py models/SOURCE.gguf Q4_K_M
```

Start from a 16-bit or Q8 file for good quality.

## Limits

- Speculative decoding helps when the reply repeats earlier text (editing, quoting). On open questions it can be slower.
- The test set is small, so small accuracy differences mean little.
- Long chats forget their beginning. There is no login.

## Test

```bash
.venv/bin/python -m pytest -q
```

## License

MIT. The models are Phi-3 (Microsoft) and TinyLlama, under their own licences.
