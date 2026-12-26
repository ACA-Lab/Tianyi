"""Load the GSplat extension built with the MetaX CUDA bridge."""

import os
from pathlib import Path

from torch.utils import cpp_extension

package = Path(__file__).parent
source = package / "cuda"
bridge = Path("/opt/maca/tools/cu-bridge")
build = Path(os.environ["TORCH_HOME"]) / "extensions" / "gsplat-c500-1.5.3"
build.mkdir(parents=True, exist_ok=True)

cpp_extension.CUDA_HOME = str(bridge)
os.environ.update(
    CXX="/opt/tianyi/apple-sharp/bin/g++",
    PYTORCH_NVCC=f"bash {bridge}/bin/cucc",
    TORCH_CUDA_ARCH_LIST="8.0",
    MAX_JOBS="4",
)

sources = sorted((source / "csrc").glob("*.cu"))
sources += sorted((source / "csrc").glob("*.cpp"))
extension = cpp_extension.load(
    name="csrc",
    sources=[str(path) for path in [*sources, source / "ext.cpp"]],
    extra_include_paths=[str(source / "include"), str(source / "csrc/third_party/glm")],
    extra_cflags=["-O3", "-Wno-attributes"],
    extra_cuda_cflags=["-O3", "-use_fast_math"],
    build_directory=str(build),
    with_cuda=True,
)


def __getattr__(name):
    return getattr(extension, name)
