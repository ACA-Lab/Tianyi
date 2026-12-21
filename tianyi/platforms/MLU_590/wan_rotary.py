"""Apply Wan rotary embeddings on CPU with the original complex128 phases."""

import ctypes
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


def compile_rotation(*, fp16=False):
    flags = set(Path("/proc/cpuinfo").read_text().split())
    if not shutil.which("gcc") or "avx2" not in flags or (fp16 and "f16c" not in flags):
        return None
    with TemporaryDirectory() as directory:
        library = Path(directory) / "rotate.so"
        source = Path(__file__).with_name("wan_rotate.c")
        command = [
            "gcc",
            "-shared",
            "-fPIC",
            "-O3",
            "-fopenmp",
            "-mavx2",
            *(["-mf16c"] if fp16 else []),
            "-ffp-contract=off",
            source,
            "-o",
            library,
        ]
        if subprocess.run(command).returncode:
            return None
        rotate = ctypes.CDLL(str(library)).rotate
        rotate.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 6
        rotate.restype = None
        return rotate


@lru_cache(maxsize=1)
def phases(table, frames, height, width, start_frame=0):
    channels = table.shape[1]
    spatial = channels // 3
    time, rows, columns = table.split((channels - 2 * spatial, spatial, spatial), dim=1)
    return torch.cat(
        [
            time[start_frame : start_frame + frames, None, None].expand(
                frames, height, width, -1
            ),
            rows[None, :height, None].expand(frames, height, width, -1),
            columns[None, None, :width].expand(frames, height, width, -1),
        ],
        dim=-1,
    ).reshape(frames * height * width, 1, channels)


def rotate_torch(host, phase):
    pairs = torch.view_as_complex(host.double().unflatten(-1, (-1, 2)))
    return torch.view_as_real(pairs * phase).flatten(-2).float().to(host.dtype)


def phase_rotation():
    rotate = compile_rotation()
    checked = False

    def apply(x, phase):
        nonlocal checked, rotate
        batch, length, heads, dim = x.shape
        if phase.shape != (length, 1, dim // 2) or dim % 4:
            raise ValueError("Incompatible Wan rotary dimensions")
        host = x.detach().cpu().contiguous()
        if rotate is None or host.dtype not in (torch.float32, torch.bfloat16):
            return rotate_torch(host, phase).to(x.device)

        out = torch.empty_like(host)
        bf16 = host.dtype == torch.bfloat16
        rotate(
            host.data_ptr(),
            phase.data_ptr(),
            out.data_ptr(),
            batch * length,
            length,
            heads,
            dim,
            bf16,
            bf16,
        )
        if not checked:
            reference = rotate_torch(host, phase)
            if not torch.equal(out, reference):
                rotate = None
                out = reference
            checked = True
        return out.to(x.device)

    return apply


def cached_rotation():
    rotate = phase_rotation()

    def apply(x, grid_sizes, freqs, start_frame=0):
        grids = grid_sizes.tolist()
        if not all(grid == grids[0] for grid in grids):
            raise ValueError(
                "Wan rotary embeddings require a single grid size per batch"
            )
        if freqs.dtype != torch.complex128 or freqs.device.type != "cpu":
            raise ValueError("Expected complex128 CPU frequencies")
        phase = phases(freqs, *grids[0], start_frame)
        return rotate(x, phase)

    return apply
