"""Copy the validated Qwen Edit dependencies from the Cambricon runtime."""

import shutil
import sys
from importlib.metadata import distribution
from pathlib import Path

PACKAGES = {
    "accelerate": "1.10.1",
    "aenum": "3.1.16",
    "diffusers": "0.36.0",
    "diffusers_mlu": "0.11.0+diffusers0.36.0",
    "einops": "0.8.1",
    "huggingface_hub": "0.36.2",
    "numpy": "2.2.6",
    "peft": "0.17.1",
    "Pillow": "11.3.0",
    "safetensors": "0.7.0",
    "tokenizers": "0.22.1",
    "torch_mlu_ops": "1.10.1+torch2.9.1",
    "transformers": "4.57.0",
}


def main(output):
    for name, version in PACKAGES.items():
        package = distribution(name)
        if package.version != version:
            raise RuntimeError(f"{name} {version} required, found {package.version}")
        for entry in package.files:
            path = Path(entry)
            if path.is_absolute() or ".." in path.parts or path.suffix == ".pyc":
                continue
            source = package.locate_file(entry)
            if source.is_file():
                target = output / path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
