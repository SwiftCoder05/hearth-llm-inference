"""Make a smaller copy of a GGUF model.

    python -m tools.quantize models/source.gguf Q4_K_M

Best from a 16-bit or Q8 source. Re-compressing an already small model works,
but loses more quality than compressing from the original.
"""
import sys
from pathlib import Path

TYPES = ["Q2_K", "Q3_K_M", "Q4_0", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]


def quantize(source, kind):
    import llama_cpp

    source = Path(source)
    target = source.with_name(f"{source.stem}-to-{kind}.gguf")
    params = llama_cpp.llama_model_quantize_default_params()
    params.ftype = getattr(llama_cpp, f"LLAMA_FTYPE_MOSTLY_{kind}")
    params.allow_requantize = True
    if llama_cpp.llama_model_quantize(str(source).encode(), str(target).encode(), params) != 0:
        raise SystemExit("Quantization failed")
    return target


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] not in TYPES:
        raise SystemExit(f"usage: python -m tools.quantize SOURCE.gguf {'|'.join(TYPES)}")
    out = quantize(sys.argv[1], sys.argv[2])
    print(f"{out}  ({out.stat().st_size / 1e9:.2f} GB)")
