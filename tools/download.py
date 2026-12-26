"""The model files Hearth knows about, and how to download them."""
import subprocess
import sys
from pathlib import Path

DIR = Path(__file__).parent.parent / "models"
HF = "https://huggingface.co/"

QUALITY = "Phi-3-mini-4k-instruct-q4.gguf"
FAST = "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
FILES = {
    QUALITY: "microsoft/Phi-3-mini-4k-instruct-gguf",
    FAST: "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
    "Phi-3-mini-4k-instruct-Q2_K.gguf": "bartowski/Phi-3-mini-4k-instruct-GGUF",
}


def download(name):
    target = DIR / name
    if target.exists():
        return
    DIR.mkdir(exist_ok=True)
    partial = DIR / (name + ".part")
    subprocess.run(["curl", "-L", "-C", "-", "--fail", "--retry", "20", "--retry-all-errors",
                    "-o", str(partial), f"{HF}{FILES[name]}/resolve/main/{name}"], check=True)
    partial.rename(target)


if __name__ == "__main__":
    # "python -m tools.download" gets what the app needs; "--all" adds the comparison model
    for name in FILES if "--all" in sys.argv else [QUALITY, FAST]:
        download(name)
