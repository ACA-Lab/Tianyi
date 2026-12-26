"""MLU mesh operations with CPU BVH construction and UV packing."""

import ctypes

import numpy as np
import torch
from cumesh.cumesh import CuMesh as BaseMesh

from .atlas import _remove_degenerate, atlas_charts
from .distance import unsigned_distance
from .fill_holes import fill_holes
from .simplify import simplify
from .vertices import vertex_normals

_BVH = ctypes.CDLL("/opt/tianyi/pixal3d/cubvh_host_builder.so")


class CuMesh:
    uv_unwrap = BaseMesh.uv_unwrap

    def init(self, vertices, faces):
        if vertices.device.type != "mlu" or faces.device != vertices.device:
            raise ValueError("CuMesh initialization requires one MLU device")
        if (
            vertices.dtype != torch.float32
            or faces.dtype != torch.int32
            or vertices.ndim != 2
            or vertices.shape[1] != 3
            or faces.ndim != 2
            or faces.shape[1] != 3
        ):
            raise ValueError("expected CuMesh FP32 vertices and int32 triangular faces")
        self.vertices, self.faces = vertices.contiguous(), faces.contiguous()
        self.charts = self.normals = None

    @property
    def num_vertices(self):
        return len(self.vertices)

    @property
    def num_faces(self):
        return len(self.faces)

    def read(self):
        return self.vertices, self.faces

    def fill_holes(self, max_hole_perimeter=3e-2):
        self.init(*fill_holes(self.vertices, self.faces, max_hole_perimeter))

    def simplify(self, target, verbose=False):
        self.init(*simplify(self.vertices, self.faces, target))

    def remove_degenerate_faces(self, abs_thresh=1e-24, rel_thresh=1e-12):
        self.init(
            self.vertices,
            _remove_degenerate(self.vertices, self.faces, abs_thresh, rel_thresh),
        )

    def compute_charts(self, **kwargs):
        self.charts = atlas_charts(self.vertices, self.faces, **kwargs)

    def read_atlas_charts(self):
        if self.charts is None:
            raise RuntimeError("CuMesh charts have not been computed")
        return self.charts

    def compute_vertex_normals(self):
        self.normals = vertex_normals(self.vertices, self.faces)

    def read_vertex_normals(self):
        if self.normals is None:
            raise RuntimeError("CuMesh vertex normals have not been computed")
        return self.normals


def _hierarchy(verts, faces, library):
    verts = verts.detach().cpu().contiguous().numpy()
    faces = faces.detach().cpu().contiguous().numpy()
    count = faces.shape[0]
    bounds = np.empty((2 * count + 1, 6), dtype=np.float32)
    links = np.empty((2 * count + 1, 3), dtype=np.int32)
    triangles = np.empty((count, 3, 3), dtype=np.float32)
    face_ids = np.empty(count, dtype=np.int64)
    fn = library.cubvh_build_host
    fn.restype = ctypes.c_int
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    fn.argtypes = (ptr, integer, ptr, integer, integer, ptr, ptr, ptr, ptr)
    n = fn(
        verts.ctypes.data,
        len(verts),
        faces.ctypes.data,
        count,
        len(bounds),
        bounds.ctypes.data,
        links.ctypes.data,
        triangles.ctypes.data,
        face_ids.ctypes.data,
    )
    if n < 1:
        raise RuntimeError(f"the original CuMesh host BVH builder returned {n}")
    return bounds[:n], links[:n], triangles, face_ids


class cuBVH:
    def __init__(self, vertices, faces):
        if vertices.device.type != "mlu" or faces.device != vertices.device:
            raise ValueError("CuMesh BVH construction requires one MLU device")
        parts = _hierarchy(vertices, faces, _BVH)
        self.hierarchy = tuple(
            torch.from_numpy(part).to(vertices.device) for part in parts
        )

    def unsigned_distance(self, points, return_uvw=False):
        return unsigned_distance(
            *self.hierarchy, points.float().contiguous(), return_uvw
        )
