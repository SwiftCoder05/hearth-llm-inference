"""Hearth: a small local chat server."""
import asyncio
import json
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Literal

import psutil
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from hearth.router import route
from tools import download as files

STATIC = Path(__file__).parent / "static"
RESULTS = Path(__file__).parent.parent / "results" / "benchmark.json"
CACHE_SIZE = 200
PAGES = {"/": "home.html", "/chat": "index.html", "/dashboard": "dashboard.html", "/how": "how.html", "/benchmarks": "benchmarks.html"}


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=32000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=32000)
    history: list[Message] = Field(default=[], max_length=100)
    max_tokens: int = Field(default=512, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0, le=2)
    model: Literal["auto", "fast", "quality"] = "auto"
    speculative: bool = False


def event(payload):
    return f"data: {json.dumps(payload)}\n\n"


def load_models():
    from hearth.model import Model

    loaded = {"quality": Model(files.DIR / files.QUALITY)}
    if (files.DIR / files.FAST).exists():
        loaded["fast"] = Model(files.DIR / files.FAST, speculative=False, context=2048)
    return loaded


def create_app(models=None):
    app = FastAPI(title="Hearth")
    cache = OrderedDict()
    routes = {"fast": 0, "quality": 0}
    stats = {"requests": 0, "cache_hits": 0, "ttft_ms": 0, "tokens_per_sec": 0, "routes": routes}
    started = time.time()
    models = models or load_models()  # load at startup, not on the first message

    async def reply(body):
        history = [m.model_dump() for m in body.history]
        if body.model == "auto":
            name, reason = route(body.message, history)
        else:
            name, reason = body.model, "chosen by you"
        if name not in models:
            name, reason = "quality", "fast model not downloaded"
        speculative = body.speculative and name == "quality"
        chosen = {"model": name, "reason": reason, "speculative": speculative}
        key = json.dumps([body.message.strip().lower(), history, body.max_tokens, body.temperature, name, speculative])
        stats["requests"] += 1

        if key in cache:
            stats["cache_hits"] += 1
            cache.move_to_end(key)
            yield event({"token": cache[key]})
            yield event({"meta": {**chosen, "cached": True}})
            return

        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()
        cancelled = threading.Event()

        def send(item):
            loop.call_soon_threadsafe(queue.put_nowait, item)

        def worker():
            try:
                for text in models[name].stream(body.message, history, body.max_tokens, body.temperature, cancelled, speculative):
                    send(("token", text))
                send(("done", None))
            except Exception as error:
                send(("error", str(error)))

        routes[name] += 1
        start = time.perf_counter()
        first = None
        parts = []
        loop.run_in_executor(None, worker)
        try:
            while True:
                kind, value = await queue.get()
                if kind == "error":
                    yield event({"error": value})
                    return
                if kind == "done":
                    break
                first = first or time.perf_counter()
                parts.append(value)
                yield event({"token": value})
        finally:
            cancelled.set()  # also runs when the browser disconnects

        seconds = time.perf_counter() - start
        text = "".join(parts)
        tokens = models[name].count_reply(text)  # one streamed piece can hold several tokens
        meta = {
            **chosen,
            "tokens": tokens,
            "ttft_ms": ((first or time.perf_counter()) - start) * 1000,
            "tokens_per_second": tokens / max(seconds, 0.001),
        }
        stats.update(ttft_ms=meta["ttft_ms"], tokens_per_sec=meta["tokens_per_second"])
        if parts:
            cache[key] = text
            if len(cache) > CACHE_SIZE:
                cache.popitem(last=False)
        yield event({"meta": meta})

    @app.post("/api/chat")
    async def chat(body: ChatRequest):
        return StreamingResponse(reply(body), media_type="text/event-stream")

    @app.get("/api/stats")
    def get_stats():
        return {**stats, "uptime_s": time.time() - started, "cpu": psutil.cpu_percent(), "ram": psutil.virtual_memory().percent}

    @app.get("/api/benchmarks")
    def benchmarks():
        return json.loads(RESULTS.read_text()) if RESULTS.exists() else {"runs": []}

    @app.get("/api/lab")
    def lab():
        found = {}
        for name in ("speculative", "quantization"):
            path = RESULTS.with_name(name + ".json")
            if path.exists():
                found[name] = json.loads(path.read_text())
        return found

    @app.post("/api/cache/clear")
    def clear_cache():
        cache.clear()
        return {"cleared": True}

    def page_handler(name):
        def show():  # no parameters, so a request can't pick the file
            return FileResponse(STATIC / name, headers={"Cache-Control": "no-cache"})
        return show

    for url, name in PAGES.items():
        app.add_api_route(url, page_handler(name), include_in_schema=False)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=int(os.getenv("PORT", "8000")))
