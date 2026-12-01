"""Prepare the notebook's float32 weight layout during the Modal image build."""
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
import hashlib

from safetensors import safe_open


def export_weights(destination):
    destination.mkdir(parents=True, exist_ok=True)
    weights = {
        "token_embeddings": "wte.weight",
        "position_embeddings": "wpe.weight",
        "final_ln_weight": "ln_f.weight",
        "final_ln_bias": "ln_f.bias",
    }
    for i in range(12):
        for output, module in {
            "ln1": "ln_1", "ln2": "ln_2", "qkv": "attn.c_attn",
            "attn_out": "attn.c_proj", "fc": "mlp.c_fc", "mlp_out": "mlp.c_proj",
        }.items():
            for param in ("weight", "bias"):
                weights[f"block{i}_{output}_{param}"] = f"h.{i}.{module}.{param}"

    with TemporaryDirectory() as temp:
        path = Path(temp) / "model.safetensors"
        urlretrieve("https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors", path)
        with path.open("rb") as checkpoint:
            digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
        if digest != "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707":
            raise ValueError("Unexpected GPT-2 checkpoint checksum")
        with safe_open(str(path), framework="np") as model:
            prefix = "" if "wte.weight" in model.keys() else "transformer."
            for output, key in weights.items():
                model.get_tensor(prefix + key).astype("<f4", copy=False).tofile(destination / f"{output}.bin")


if __name__ == "__main__":
    export_weights(Path("/work/exports"))
