"""Extract a surface with DISO's CPU forward pass and triangulate on C500."""

import ctypes
from pathlib import Path

import numpy as np
import torch
from torch import nn

library = ctypes.CDLL(str(Path(__file__).with_name("dmc.so")))
library.extract.restype = None
library.release_mesh.restype = None


def copy_buffer(address, scalar, shape):
    pointer = ctypes.cast(address, ctypes.POINTER(scalar))
    return torch.from_numpy(np.ctypeslib.as_array(pointer, shape=shape).copy())


class DiffDMC(nn.Module):
    def __init__(self, dtype=torch.float32):
        super().__init__()
        self.dtype = dtype

    def compute(self, grid, deform, isovalue):
        if deform is not None:
            raise ValueError("ActionMesh uses an undeformed density grid")
        values = grid.detach().cpu().float().contiguous()
        sizes = (ctypes.c_int * 2)()
        buffers = (ctypes.c_void_p * 2)()
        library.extract(
            ctypes.c_void_p(values.data_ptr()),
            *values.shape,
            ctypes.c_float(isovalue),
            sizes,
            buffers,
        )
        try:
            vertices = copy_buffer(buffers[0], ctypes.c_float, (sizes[0], 3))
            faces = copy_buffer(buffers[1], ctypes.c_int, (sizes[1], 4))
        finally:
            library.release_mesh(buffers)
        return vertices.to(grid.device), faces.to(grid.device)
