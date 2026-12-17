"""Build MOFA's SoftSplat forward kernel with the MetaX toolchain."""

import ast
import os
import shutil
import sys
from pathlib import Path

from torch.utils.cpp_extension import load

os.environ["CXX"] = str(Path.cwd() / "cxx")
root = Path(sys.argv[1])
source = root / "models/softsplat.py"
text = source.read_text()
kernel = next(
    call.args[1].value
    for call in ast.walk(ast.parse(text))
    if isinstance(call, ast.Call)
    and isinstance(call.func, ast.Name)
    and call.func.id == "cuda_kernel"
    and call.args[0].value == "softsplat_out"
)
kernel = kernel.replace('extern "C"', "template<typename scalar_t>")
kernel = kernel.replace("{{type}}", "scalar_t").replace(
    "const int n,",
    "const int n, Layout tenIn_meta, Layout tenFlow_meta, Layout tenOut_meta,",
)
Path("softsplat.cuh").write_text(kernel)
flags = ["-O2", "-g0", "-std=c++20"]
module = load(
    "mofa_softsplat_native",
    ["bindings.cpp", "forward.cu"],
    extra_cflags=flags,
    extra_cuda_cflags=flags,
    build_directory=".",
)
shutil.copy2(module.__file__, root)
body = text[text.index("def softsplat(") : text.index("        if tenIn.is_cuda")]
source.write_text(
    "import torch\nimport mofa_softsplat_native\n\n"
    + body
    + "        mofa_softsplat_native.forward(tenIn, tenFlow, tenOut)\n"
    + "        return tenOut\n"
)
