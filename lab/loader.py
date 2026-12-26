"""The PyTorch models used by the lab: a small draft and a bigger target with one tokenizer."""
import time
from pathlib import Path

DIR = Path(__file__).parent.parent / "models" / "hf"
DRAFT = "HuggingFaceTB/SmolLM2-135M-Instruct"
TARGET = "HuggingFaceTB/SmolLM2-1.7B-Instruct"


def download(repo):
    from huggingface_hub import snapshot_download

    for attempt in range(20):  # downloads resume where they stopped
        try:
            return snapshot_download(repo, local_dir=DIR / repo.split("/")[1],
                                     allow_patterns=["*.json", "*.safetensors", "*.txt"],
                                     ignore_patterns=["onnx/*"])
        except Exception as error:
            print(f"retry {attempt + 1}: {error}")
            time.sleep(5)
    raise SystemExit(f"Could not download {repo}")


def load(repo, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = download(repo)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16).eval().to(device)
    return model, AutoTokenizer.from_pretrained(path)


def encode(tokenizer, prompt):
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                         add_generation_prompt=True, return_dict=True)["input_ids"]


if __name__ == "__main__":
    download(DRAFT)
    download(TARGET)
    print("downloaded")
