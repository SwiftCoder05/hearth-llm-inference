"""Benchmark every model in models/, with and without speculative decoding.

    python -m tools.bench          (stop the app first, so memory and speed are fair)

Each setup runs in its own process so memory figures don't mix.
Results go to results/benchmark.json and show on the Benchmarks page.
"""
import json
import platform
import re
import statistics
import subprocess
import sys
import threading
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results" / "benchmark.json"


def passed(task, output):
    """Check one answer against its task's rules."""
    text = output.strip().lower()
    words = text.split()
    if "number" in task:
        numbers = re.findall(r"\d+(?:\.\d+)?", text)
        return bool(numbers) and numbers[-1] == task["number"]
    if "exact" in task:
        return output.strip().rstrip(".") == task["exact"]
    return (all(k.lower() in text for k in task.get("contains", []))
            and not any(k.lower() in text for k in task.get("absent", []))
            and len(words) <= task.get("max_words", 10**9)
            and ("lines" not in task or len([l for l in text.splitlines() if l.strip()]) == task["lines"]))


def run_one(path, speculative):
    import psutil
    from hearth.model import Model

    process = psutil.Process()
    start = time.perf_counter()
    model = Model(path, speculative=speculative)
    load_s = time.perf_counter() - start
    list(model.stream("Hi", [], 4, 0.0, threading.Event(), speculative))  # warm up

    rows = []
    for line in (ROOT / "data" / "tasks.jsonl").read_text().splitlines():
        task = json.loads(line)
        start = time.perf_counter()
        first, parts = None, []
        for piece in model.stream(task["prompt"], [], 128, 0.0, threading.Event(), speculative):
            first = first or time.perf_counter()
            parts.append(piece)
        end = time.perf_counter()
        output = "".join(parts)
        tokens = len(model.llm.tokenize(output.encode(), add_bos=False))
        rows.append({"category": task["category"], "passed": passed(task, output),
                     "ttft_s": (first or end) - start, "tokens": tokens, "seconds": end - start})

    def summary(items):
        return {"accuracy": sum(r["passed"] for r in items) / len(items),
                "tokens_per_second": sum(r["tokens"] for r in items) / sum(r["seconds"] for r in items)}

    ttfts = sorted(r["ttft_s"] for r in rows)
    return {
        "model": Path(path).name,
        "speculative": speculative,
        "size_gb": Path(path).stat().st_size / 1e9,
        "memory_gb": process.memory_info().rss / 1e9,
        "load_s": load_s,
        "ttft_p50_s": statistics.median(ttfts),
        "ttft_p95_s": ttfts[int(0.95 * (len(ttfts) - 1))],
        **summary(rows),
        "categories": {c: summary([r for r in rows if r["category"] == c]) for c in dict.fromkeys(r["category"] for r in rows)},
    }


def main():
    files = sorted((ROOT / "models").glob("*.gguf"))
    if not files:
        raise SystemExit("No models found. Run: python -m tools.download --all")
    runs = []
    for path in files:
        for speculative in (False, True):
            print(f"{path.name}  speculative={speculative}", flush=True)
            done = subprocess.run([sys.executable, "-m", "tools.bench", "--one", str(path), str(int(speculative))],
                                  capture_output=True, text=True, cwd=ROOT)
            if done.returncode:
                print(done.stderr[-800:])
                continue
            runs.append(json.loads(done.stdout.splitlines()[-1]))
            r = runs[-1]
            print(f"  accuracy {r['accuracy']:.0%}, {r['tokens_per_second']:.1f} tok/s, {r['memory_gb']:.2f} GB")
    RESULTS.parent.mkdir(exist_ok=True)
    tasks = len((ROOT / "data" / "tasks.jsonl").read_text().splitlines())
    RESULTS.write_text(json.dumps({"date": str(date.today()), "machine": f"{platform.system()} {platform.machine()}",
                                   "tasks": tasks, "runs": runs}, indent=2))
    print(f"Saved {RESULTS}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--one"]:
        print(json.dumps(run_one(sys.argv[2], sys.argv[3] == "1")))
    else:
        main()
