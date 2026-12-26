"""INT8 and INT4 weight quantization, written from scratch, with an evaluation.

A weight matrix is stored as small integers plus one scale per group of values:
    scale = max(|w|) in the group / largest integer      (127 for INT8, 7 for INT4)
    q     = round(w / scale)
    w'    = q * scale                                     (rebuilt at run time)
INT4 packs two values into each byte. Only the weights are quantized; the maths
still runs in 16-bit, so this saves memory but does not make inference faster.

    python -m lab.quant          (compares fp16, int8 and int4 on the target model)
"""
import json
import math
import time
from datetime import date
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results" / "quantization.json"


def quantize(weight, bits, group=None):
    """Symmetric quantization of a (rows, cols) matrix. group=None: one scale per row."""
    rows, cols = weight.shape
    group = group or cols
    top = 2 ** (bits - 1) - 1
    pad = (-cols) % group
    blocks = nn.functional.pad(weight.float(), (0, pad)).reshape(rows, -1, group)
    scale = blocks.abs().amax(-1, keepdim=True).clamp(min=1e-8) / top
    q = torch.clamp(torch.round(blocks / scale), -top, top).to(torch.int8)
    return q.reshape(rows, -1), scale.squeeze(-1).to(torch.float16)


def dequantize(q, scale, cols):
    rows, groups = scale.shape
    # rebuild in the scale's own 16-bit type: 32-bit would double the memory traffic
    blocks = q.reshape(rows, groups, -1).to(scale.dtype) * scale.unsqueeze(-1)
    return blocks.reshape(rows, -1)[:, :cols]


def pack4(q):
    """Two 4-bit values (-7..7) per byte."""
    if q.shape[1] % 2:
        q = nn.functional.pad(q, (0, 1))
    u = (q + 8).to(torch.uint8)
    return u[:, 0::2] | (u[:, 1::2] << 4)


def unpack4(packed):
    pairs = torch.stack((packed & 15, packed >> 4), dim=-1)
    return pairs.reshape(packed.shape[0], -1).to(torch.int8) - 8


class QuantLinear(nn.Module):
    """Drop-in replacement for nn.Linear that stores integer weights."""

    def __init__(self, linear, bits, group=None):
        super().__init__()
        self.bits, self.cols = bits, linear.in_features
        q, scale = quantize(linear.weight.data.cpu(), bits, group)
        device = linear.weight.device
        self.register_buffer("data", (pack4(q) if bits == 4 else q).to(device))
        self.register_buffer("scale", scale.to(device))
        self.bias = linear.bias

    def weight(self):
        q = unpack4(self.data) if self.bits == 4 else self.data
        width = self.scale.shape[1] * (q.shape[1] // self.scale.shape[1])
        return dequantize(q[:, :width], self.scale, self.cols)

    def forward(self, x):
        return nn.functional.linear(x, self.weight().to(x.dtype), self.bias)


def quantize_model(model, bits, group=None):
    """Replace every Linear layer in place. Returns the mean relative weight error."""
    shared = model.get_input_embeddings().weight
    errors = []
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            # a layer tied to the embedding stays: quantizing it would ADD a copy
            if isinstance(child, nn.Linear) and child.weight is not shared:
                new = QuantLinear(child, bits, group)
                original = child.weight.data.float()
                errors.append(float((new.weight().float() - original).norm() / original.norm()))
                setattr(parent, name, new)
    return sum(errors) / len(errors)


def model_bytes(model):
    tensors = {id(t): t for t in [*model.parameters(), *model.buffers()]}
    return sum(t.numel() * t.element_size() for t in tensors.values())


TEXT = """The water cycle describes how water moves around the Earth. Heat from the sun
evaporates water from oceans and lakes. The vapour rises, cools and condenses into
clouds. When the droplets grow heavy they fall as rain or snow, which collects in
rivers and eventually returns to the sea, where the cycle begins again."""


@torch.inference_mode()
def next_token_logits(model, ids, device):
    return model(input_ids=torch.tensor([ids], device=device)).logits[0].float().cpu()


def evaluate(model, tokenizer, device, reference):
    from tools.bench import passed
    from lab.loader import encode
    from lab.specdec import CachedLM, generate_plain

    ids = tokenizer(TEXT)["input_ids"]
    logits = next_token_logits(model, ids, device)
    loss = nn.functional.cross_entropy(logits[:-1], torch.tensor(ids[1:]))
    lm = CachedLM(model, device)
    results, tokens, start = [], 0, time.perf_counter()
    for line in (ROOT / "data" / "tasks.jsonl").read_text().splitlines():
        task = json.loads(line)
        out = generate_plain(lm, encode(tokenizer, task["prompt"]), 48, eos=tokenizer.eos_token_id)
        tokens += len(out)
        results.append(passed(task, tokenizer.decode(out, skip_special_tokens=True)))
    return {
        "size_mb": model_bytes(model) / 1e6,
        "perplexity": math.exp(float(loss)),
        "same_next_token_as_fp16": 1.0 if reference is None else float((logits.argmax(-1) == reference).float().mean()),
        "task_accuracy": sum(results) / len(results),
        "tokens_per_second": tokens / (time.perf_counter() - start),
    }, logits.argmax(-1)


def main():
    from lab.loader import TARGET, load

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    runs, reference = [], None
    setups = [("fp16", None, None), ("int8", 8, None), ("int4, groups of 64", 4, 64), ("int4, one scale per row", 4, None)]
    for name, bits, group in setups:
        model, tokenizer = load(TARGET, device)  # fresh copy each time
        error = quantize_model(model, bits, group) if bits else 0.0
        result, predictions = evaluate(model, tokenizer, device, reference)
        reference = predictions if reference is None else reference
        runs.append({"name": name, "weight_error": error, **result})
        print(f"{name}: {result['size_mb']:.0f} MB, error {error:.2%}, perplexity {result['perplexity']:.2f}, "
              f"accuracy {result['task_accuracy']:.0%}, {result['tokens_per_second']:.1f} tok/s", flush=True)
        del model
        if device == "mps":
            torch.mps.empty_cache()
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps({"date": str(date.today()), "model": TARGET, "device": device, "runs": runs}, indent=2))


if __name__ == "__main__":
    main()
