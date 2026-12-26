"""Inference: a llama.cpp model with optional speculative decoding."""
import threading

# Replies degrade once the input gets long with Phi-3 here, so stay well under 4096
INPUT_LIMIT = 2000
STOPS = ["<|end|>", "<|user|>", "<|assistant|>", "<|endoftext|>", "</s>"]

# One lock for all models: they share the GPU and llama.cpp is not thread-safe
LOCK = threading.Lock()


def fit_history(history, prompt, count, max_tokens):
    """Return the chat messages to send, dropping the oldest turns that don't fit."""
    budget = INPUT_LIMIT - min(max_tokens, 512) - count(prompt)
    kept = []
    for message in reversed(history):
        budget -= count(message["content"])
        if budget < 0:
            break
        kept.insert(0, message)
    while kept and kept[0]["role"] != "user":
        kept.pop(0)
    return kept + [{"role": "user", "content": prompt}]


class Model:
    def __init__(self, path, speculative=True, context=4096):
        from llama_cpp import Llama
        from llama_cpp.llama_speculative import LlamaPromptLookupDecoding

        # Speculative decoding (prompt lookup): guess the next tokens by finding the
        # last few tokens earlier in the text, then let the model verify them in one
        # pass. It needs logits for every position (logits_all), which costs memory.
        self.draft = LlamaPromptLookupDecoding(num_pred_tokens=10) if speculative else None
        self.llm = Llama(model_path=str(path), n_ctx=context, n_gpu_layers=-1,
                         logits_all=speculative, verbose=False)
        self.lock = LOCK

    def count(self, text):
        return len(self.llm.tokenize(text.encode())) + 8  # plus chat markers

    def count_reply(self, text):
        return len(self.llm.tokenize(text.encode(), add_bos=False))

    def stream(self, prompt, history, max_tokens, temperature, cancelled, speculative=False):
        """Yield pieces of the reply until it ends or `cancelled` is set."""
        with self.lock:
            if cancelled.is_set():
                return
            self.llm.draft_model = self.draft if speculative else None
            chunks = self.llm.create_chat_completion(
                messages=fit_history(history, prompt, self.count, max_tokens),
                max_tokens=max_tokens,
                temperature=temperature,
                repeat_penalty=1.1,
                stop=STOPS,
                stream=True,
            )
            for chunk in chunks:
                if cancelled.is_set():
                    return
                text = chunk["choices"][0]["delta"].get("content")
                if text:
                    yield text
