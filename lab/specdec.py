"""Speculative decoding with a draft model (Leviathan et al., 2023), written from scratch.

The small draft model proposes k tokens one at a time. The big target model then
scores all k in ONE forward pass. Each proposed token x is kept with probability
min(1, p(x)/q(x)), where p is the target and q the draft. At the first rejection we
sample from max(0, p - q) instead. The output then follows exactly the target's
distribution: the draft changes the speed, not the result.

    python -m lab.specdec        (benchmarks plain vs speculative decoding)
"""
import json
import time
from datetime import date
from pathlib import Path

import torch

RESULTS = Path(__file__).parent.parent / "results" / "speculative.json"


def to_probs(logits, temperature):
    logits = logits.float().cpu()
    if temperature == 0:  # greedy: all probability on the best token
        return torch.zeros_like(logits).scatter_(-1, logits.argmax(-1, keepdim=True), 1.0)
    return torch.softmax(logits / temperature, dim=-1)


def sample(probs, generator=None):
    return int(torch.multinomial(probs, 1, generator=generator))


def verify(drafted, q, p, generator=None):
    """Accept or reject drafted tokens.

    drafted: k token ids. q: k draft distributions. p: k+1 target distributions.
    Returns (new tokens, number of drafted tokens accepted). Always returns at
    least one new token, so every round makes progress.
    """
    out = []
    for i, token in enumerate(drafted):
        ratio = float(p[i][token] / q[i][token])
        if float(torch.rand(1, generator=generator)) < ratio:
            out.append(token)
            continue
        leftover = torch.clamp(p[i] - q[i], min=0)  # what the draft under-weighted
        out.append(sample(leftover / leftover.sum(), generator))
        return out, i
    out.append(sample(p[len(drafted)], generator))  # all accepted: one bonus token
    return out, len(drafted)


class CachedLM:
    """A Hugging Face model with a KV cache that can be rolled back."""

    def __init__(self, model, device):
        from transformers import DynamicCache

        self.model, self.device, self.new_cache = model, device, DynamicCache
        self.reset()

    def reset(self):
        self.cache = self.new_cache()

    def length(self):
        return self.cache.get_seq_length()

    @torch.inference_mode()
    def logits(self, ids, n):
        """Feed the ids the cache hasn't seen; return logits for the last n positions."""
        new = torch.tensor([ids[self.length():]], device=self.device)
        return self.model(input_ids=new, past_key_values=self.cache, use_cache=True).logits[0, -n:]

    def crop(self, length):
        """Forget cache entries past `length` (they belonged to rejected tokens)."""
        if self.length() > length:
            self.cache.crop(length - self.length())  # negative: how many to remove


def generate_plain(target, ids, max_new, temperature=0.0, eos=None, generator=None):
    tokens = list(ids)
    target.reset()
    while len(tokens) - len(ids) < max_new:
        token = sample(to_probs(target.logits(tokens, 1), temperature)[0], generator)
        tokens.append(token)
        if token == eos:
            break
    return tokens[len(ids):]


def generate_speculative(target, draft, ids, max_new, k=4, temperature=0.0, eos=None, generator=None):
    tokens = list(ids)
    target.reset()
    draft.reset()
    drafted_total = accepted_total = rounds = 0
    while len(tokens) - len(ids) < max_new:
        # 1. draft k tokens, one forward pass each
        proposal, q = list(tokens), []
        for _ in range(k):
            probs = to_probs(draft.logits(proposal, 1), temperature)[0]
            q.append(probs)
            proposal.append(sample(probs, generator))
        # 2. score them all in one target pass (k+1 positions)
        p = to_probs(target.logits(proposal, k + 1), temperature)
        # 3. accept or reject
        new, accepted = verify(proposal[len(tokens):], q, p, generator)
        rounds += 1
        drafted_total += k
        accepted_total += accepted
        if eos in new:
            tokens += new[:new.index(eos) + 1]
            break
        tokens += new
        # 4. roll both caches back to the last confirmed token (not yet fed)
        target.crop(len(tokens) - 1)
        draft.crop(len(tokens) - 1)
    stats = {"rounds": rounds, "drafted": drafted_total, "accepted": accepted_total}
    return tokens[len(ids):][:max_new], stats


PROMPTS = [
    "Explain what a hash table is.",
    "Write a Python function that returns the factorial of a number.",
    "Count from 1 to 30, separated by commas.",
    "Rewrite this sentence, changing only Monday to Friday: The weekly review meeting is on Monday at ten in the large room.",
    "What are three differences between TCP and UDP?",
    "Tell me a short story about a robot learning to cook.",
]


def main():
    from lab.loader import DRAFT, TARGET, encode, load

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    big, tokenizer = load(TARGET, device)
    small, _ = load(DRAFT, device)
    target, draft = CachedLM(big, device), CachedLM(small, device)
    eos = tokenizer.eos_token_id
    prompts = [encode(tokenizer, p) for p in PROMPTS]
    max_new = 80
    for ids in prompts[:2]:  # warm up the GPU
        generate_plain(target, ids, 8)
        generate_speculative(target, draft, ids, 8)

    def timed(run):
        outputs, start = [], time.perf_counter()
        for ids in prompts:
            outputs.append(run(ids))
        return outputs, time.perf_counter() - start

    plain, seconds = timed(lambda ids: generate_plain(target, ids, max_new, eos=eos))
    plain_speed = sum(map(len, plain)) / seconds
    print(f"plain: {plain_speed:.1f} tok/s")
    runs = []
    for k in (2, 4, 6):
        results, seconds = timed(lambda ids: generate_speculative(target, draft, ids, max_new, k=k, eos=eos))
        outputs = [r[0] for r in results]
        stats = [r[1] for r in results]
        speed = sum(map(len, outputs)) / seconds
        runs.append({
            "k": k,
            "tokens_per_second": speed,
            "speedup": speed / plain_speed,
            "acceptance_rate": sum(s["accepted"] for s in stats) / sum(s["drafted"] for s in stats),
            "tokens_per_target_pass": sum(map(len, outputs)) / sum(s["rounds"] for s in stats),
            "same_output_as_plain": sum(a == b for a, b in zip(outputs, plain)),
            "per_prompt_accept": [s["accepted"] / s["drafted"] for s in stats],
        })
        r = runs[-1]
        print(f"k={k}: {speed:.1f} tok/s ({r['speedup']:.2f}x), accepted {r['acceptance_rate']:.0%}, "
              f"{r['same_output_as_plain']}/{len(prompts)} outputs identical to plain")
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps({"date": str(date.today()), "draft": DRAFT, "target": TARGET, "device": device,
                                   "prompts": PROMPTS, "plain_tokens_per_second": plain_speed, "runs": runs}, indent=2))


if __name__ == "__main__":
    main()
