import pytest

torch = pytest.importorskip("torch")

from lab.quant import QuantLinear, dequantize, model_bytes, pack4, quantize, unpack4
from lab.specdec import CachedLM, generate_plain, generate_speculative, to_probs, verify


class ToyLM:
    """Next token depends on the last one, via a fixed random table."""

    def __init__(self, seed, vocab=20):
        self.table = torch.randn(vocab, vocab, generator=torch.Generator().manual_seed(seed)) * 3
        self.reset()

    def reset(self):
        self.seen = []

    def logits(self, ids, n):
        assert ids[:len(self.seen)] == self.seen, "cache holds rejected tokens"
        assert len(ids) - len(self.seen) >= n
        self.seen = list(ids)
        return self.table[torch.tensor(ids[-n:])]

    def crop(self, length):
        self.seen = self.seen[:length]


@pytest.mark.parametrize("k", [1, 3, 5])
def test_greedy_speculative_matches_plain(k):
    target, draft = ToyLM(1), ToyLM(2)
    plain = generate_plain(target, [3], 40)
    spec, stats = generate_speculative(target, draft, [3], 40, k=k)
    assert spec == plain
    assert 0 <= stats["accepted"] <= stats["drafted"]


def test_perfect_draft_is_always_accepted():
    _, stats = generate_speculative(ToyLM(1), ToyLM(1), [3], 30, k=4)
    assert stats["accepted"] == stats["drafted"]


def test_verify_keeps_the_target_distribution():
    g = torch.Generator().manual_seed(0)
    p = to_probs(torch.tensor([2.0, 1.0, 0.0, -1.0]), 1.0)
    q = to_probs(torch.tensor([-1.0, 0.0, 1.0, 2.0]), 1.0)  # a bad draft
    counts = torch.zeros(4)
    for _ in range(20000):
        drafted = int(torch.multinomial(q, 1, generator=g))
        counts[verify([drafted], [q], [p, p], g)[0][0]] += 1
    assert torch.allclose(counts / counts.sum(), p, atol=0.015)


@pytest.mark.parametrize("bits,group", [(8, None), (4, 8), (4, None)])
def test_quantization_error_is_within_half_a_step(bits, group):
    w = torch.randn(5, 30, generator=torch.Generator().manual_seed(0))
    q, scale = quantize(w, bits, group)
    back = dequantize(q, scale, 30)
    assert back.shape == w.shape
    assert (back - w).abs().max() <= scale.max() / 2 + 1e-3


def test_int4_packing_round_trips_and_halves_memory():
    q = torch.randint(-7, 8, (3, 16), dtype=torch.int8)
    assert torch.equal(unpack4(pack4(q)), q)
    assert pack4(q).numel() == q.numel() // 2
    linear = torch.nn.Linear(128, 64, bias=False).half()
    assert model_bytes(QuantLinear(linear, 4, 64)) < model_bytes(linear) / 3


def test_rollback_on_a_real_transformers_cache():
    """A tiny random Llama: after rolling back, greedy output must still match."""
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.LlamaConfig(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2)
    big = CachedLM(transformers.LlamaForCausalLM(config).eval(), "cpu")
    small = CachedLM(transformers.LlamaForCausalLM(config).eval(), "cpu")  # different random weights
    plain = generate_plain(big, [1, 2, 3], 25)
    spec, stats = generate_speculative(big, small, [1, 2, 3], 25, k=4)
    assert spec == plain and stats["accepted"] < stats["drafted"]
