"""Install the LayerStyle helpers used by the recorded aspect-ratio node."""

import ast
import sys
from pathlib import Path

FUNCTIONS = (
    "log",
    "pil2tensor",
    "tensor2pil",
    "image2mask",
    "num_round_up_to_multiple",
    "fit_resize_image",
    "is_valid_mask",
)


def install(source, output):
    lines = source.read_bytes().splitlines(keepends=True)
    functions = {
        node.name: b"".join(lines[node.lineno - 1 : node.end_lineno])
        for node in ast.parse(b"".join(lines)).body
        if isinstance(node, ast.FunctionDef)
    }
    imports = b"import numpy as np\nimport torch\nfrom PIL import Image\n\n"
    output.write_bytes(
        imports + b"\n\n".join(functions[name] for name in FUNCTIONS) + b"\n"
    )


if __name__ == "__main__":
    install(Path(sys.argv[1]), Path(sys.argv[2]))
