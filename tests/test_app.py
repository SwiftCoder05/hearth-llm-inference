import json

from fastapi.testclient import TestClient

from hearth.app import create_app
from hearth.model import fit_history
from hearth.router import route
from tools.bench import passed


class FakeModel:
    calls = 0

    def stream(self, prompt, history, max_tokens, temperature, cancelled, speculative=False):
        self.calls += 1
        yield "Hello "
        yield "there"

    def count_reply(self, text):
        return 2


def make():
    models = {"quality": FakeModel(), "fast": FakeModel()}
    return TestClient(create_app(models)), models


def events(response):
    return [json.loads(line[6:]) for line in response.text.split("\n\n") if line]


def test_router():
    assert route("Who wrote Hamlet?", [])[0] == "fast"
    assert route("Hi there", [])[0] == "quality"
    assert route("Explain recursion", [])[0] == "quality"
    assert route("What is 12*9", [])[0] == "quality"
    assert route("Hi", [{"role": "user", "content": "x"}])[0] == "quality"


def test_routes_streams_and_caches():
    client, models = make()
    first = events(client.post("/api/chat", json={"message": "Who wrote Hamlet?"}))
    again = events(client.post("/api/chat", json={"message": "who wrote hamlet? "}))
    assert [e["token"] for e in first if "token" in e] == ["Hello ", "there"]
    assert first[-1]["meta"]["model"] == "fast"
    assert again[0]["token"] == "Hello there" and again[1]["meta"]["cached"]
    assert models["fast"].calls == 1 and models["quality"].calls == 0


def test_model_can_be_chosen():
    client, models = make()
    meta = events(client.post("/api/chat", json={"message": "Hi", "model": "quality", "speculative": True}))[-1]["meta"]
    assert meta["model"] == "quality" and meta["speculative"] and models["quality"].calls == 1


def test_old_turns_are_dropped():
    history = [{"role": "user", "content": "a" * 1900}, {"role": "assistant", "content": "b"},
               {"role": "user", "content": "recent"}, {"role": "assistant", "content": "ok"}]
    sent = fit_history(history, "now", len, 512)
    assert [m["content"] for m in sent] == ["recent", "ok", "now"]


def test_benchmark_scoring():
    assert passed({"number": "7"}, "8 boxes? No, the answer is 7.")
    assert not passed({"contains": ["paris"], "max_words": 1}, "It is Paris")
    assert passed({"lines": 3}, "apple\nbanana\nmango")


def test_pages_load():
    client, _ = make()
    for path in ["/", "/chat", "/dashboard", "/how", "/benchmarks"]:
        assert client.get(path).status_code == 200
    assert "create_app" not in client.get("/?page=../app.py").text
