"""Bake Pixal3D UV textures with the fixed 4096-pixel viewport layout."""

import ctypes
from pathlib import Path

import numpy as np
import torch

from .clip import process_viewport
from .geometry import CR_DEPTH_MAX, CR_TILE_LOG2, shader_sample_pixel, viewport_layout
from .tiles import ordered_tiles, setup_arrays


def _float_to_triidx(value):
    array = np.asarray(value, dtype=np.float32)
    bits = array.view(np.uint32)
    return np.where(
        bits >= np.uint32(0x4A800000),
        bits - np.uint32(0x4A800000),
        array.astype(np.uint32),
    ).astype(np.int64)


def coverage_from_lut(table, helper, setup, tile_x, tile_y, viewport):
    base_x = (tile_x << (CR_TILE_LOG2 + 4)) - ((viewport.size_x - 1) << 3)
    base_y = (tile_y << (CR_TILE_LOG2 + 4)) - ((viewport.size_y - 1) << 3)
    v0x = setup.p0[0] - base_x
    v0y = setup.p0[1] - base_y
    v01x = setup.p1[0] - setup.p0[0]
    v01y = setup.p1[1] - setup.p0[1]
    v20x = setup.p0[0] - setup.p2[0]
    v20y = setup.p0[1] - setup.p2[1]
    c01 = int(helper.m002044_cover8x8_exact_fast(table, v0x, v0y, v01x, v01y))
    c12 = int(
        helper.m002044_cover8x8_exact_fast(
            table, v0x + v01x, v0y + v01y, -v01x - v20x, -v01y - v20y
        )
    )
    c20 = int(helper.m002044_cover8x8_exact_fast(table, v0x, v0y, v20x, v20y))
    return c01 & c12 & c20


def _winners(setups, viewport, table, helper):
    # A tie goes to the last submitted face, including across tile batches.
    winners = {}
    records = setup_arrays(setups, viewport)
    for tile_x, tile_y, ids in ordered_tiles(records):
        depths = {}
        for index in ids:
            setup = setups[index]
            mask = coverage_from_lut(table, helper, setup, tile_x, tile_y, viewport)
            while mask:
                bit = mask & -mask
                mask ^= bit
                local = bit.bit_length() - 1
                x = tile_x * 8 + (local & 7)
                y = tile_y * 8 + (local >> CR_TILE_LOG2)
                depth = (setup.zx * x + setup.zy * y + setup.zb) & 0xFFFFFFFF
                pixel = (viewport.offset_x + x, viewport.offset_y + y)
                if depth <= depths.get(pixel, CR_DEPTH_MAX):
                    depths[pixel] = depth
                    winners[pixel] = setup.face_id
    return winners


def _shade(winners, positions, triangles, out_np):
    if len(winners) <= 4096:
        for (x, y), face in winners.items():
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                out_np[0, y, x] = shader_sample_pixel(x, y, face, positions, triangles)
        return
    pixels = np.asarray(sorted(winners), dtype=np.int64)
    face_ids = np.asarray([winners[tuple(pixel)] for pixel in pixels], dtype=np.int64)
    local_triangles = triangles[face_ids - 1]
    p0 = np.asarray(positions[local_triangles[:, 0]], dtype=np.float32)
    p1 = np.asarray(positions[local_triangles[:, 1]], dtype=np.float32)
    p2 = np.asarray(positions[local_triangles[:, 2]], dtype=np.float32)
    px = pixels[:, 0].astype(np.float32)
    py = pixels[:, 1].astype(np.float32)
    xs = np.float32(2.0) / np.float32(4096.0)
    xo = np.float32(1.0) / np.float32(4096.0) - np.float32(1.0)
    ys, yo = xs, xo
    fx = np.multiply(px, xs, dtype=np.float32) + xo
    fy = np.multiply(py, ys, dtype=np.float32) + yo
    p0x = p0[:, 0] - np.multiply(fx, p0[:, 3], dtype=np.float32)
    p0y = p0[:, 1] - np.multiply(fy, p0[:, 3], dtype=np.float32)
    p1x = p1[:, 0] - np.multiply(fx, p1[:, 3], dtype=np.float32)
    p1y = p1[:, 1] - np.multiply(fy, p1[:, 3], dtype=np.float32)
    p2x = p2[:, 0] - np.multiply(fx, p2[:, 3], dtype=np.float32)
    p2y = p2[:, 1] - np.multiply(fy, p2[:, 3], dtype=np.float32)
    a0 = p1x * p2y - p1y * p2x
    a1 = p2x * p0y - p2y * p0x
    a2 = p0x * p1y - p0y * p1x
    iw = np.float32(1.0) / (a0 + a1 + a2)
    b0 = np.clip(a0 * iw, np.float32(0), np.float32(1))
    b1 = np.clip(a1 * iw, np.float32(0), np.float32(1))
    bs = np.float32(1.0) / np.maximum(b0 + b1, np.float32(1.0))
    b0 = b0 * bs
    b1 = b1 * bs
    z = p0[:, 2] * a0 + p1[:, 2] * a1 + p2[:, 2] * a2
    w = p0[:, 3] * a0 + p1[:, 3] * a1 + p2[:, 3] * a2
    zw = np.clip(z / w, np.float32(-1), np.float32(1))
    out_np[0, pixels[:, 1], pixels[:, 0], 0] = b0
    out_np[0, pixels[:, 1], pixels[:, 0], 1] = b1
    out_np[0, pixels[:, 1], pixels[:, 0], 2] = zw
    out_np[0, pixels[:, 1], pixels[:, 0], 3] = face_ids.astype(np.float32)


class Rasterizer:
    def __init__(self):
        root = Path("/opt/tianyi/pixal3d")
        table = (root / "COVER8X8_LUT.bin").read_bytes()
        self.table = (ctypes.c_uint64 * 768).from_buffer_copy(table)
        self.helper = ctypes.CDLL(str(root / "lut_fast.so"))
        mask = self.helper.m002044_cover8x8_exact_fast
        mask.argtypes = [ctypes.POINTER(ctypes.c_uint64)] + [ctypes.c_int32] * 4
        mask.restype = ctypes.c_uint64
        self.views = viewport_layout(4096, 4096)

    def rasterize(self, pos, tri, resolution):
        if tuple(resolution) != (4096, 4096):
            raise ValueError("Pixal3D texture resolution must be 4096 × 4096")
        positions = pos.detach().cpu().contiguous().numpy()
        triangles = tri.detach().cpu().contiguous().numpy()
        out = torch.zeros((1, 4096, 4096, 4), dtype=torch.float32, device="cpu")
        for view in self.views:
            setups = process_viewport(positions[0], triangles, view)
            winners = _winners(setups, view, self.table, self.helper)
            _shade(winners, positions[0], triangles, out.numpy())
        return out.to(pos.device)

    def interpolate(self, attr, rast, tri):
        rast = rast.contiguous()
        attributes = attr.detach().cpu().numpy()
        raster = rast.detach().cpu().numpy()
        triangles = tri.detach().cpu().numpy()
        if attributes.ndim == 2:
            attributes = attributes[None, ...]
        if attributes.shape[0] != 1 or raster.shape != (1, 4096, 4096, 4):
            raise ValueError("interpolation shape mismatch")
        face_ids = _float_to_triidx(raster[0, :, :, 3])
        valid = (face_ids > 0) & (face_ids <= len(triangles))
        ys, xs = np.nonzero(valid)
        output = np.zeros((1, 4096, 4096, attributes.shape[2]), dtype=np.float32)
        if len(xs):
            ids = face_ids[ys, xs] - 1
            indices = triangles[ids]
            p = attributes[0][indices]
            b0 = raster[0, ys, xs, 0].astype(np.float32)
            b1 = raster[0, ys, xs, 1].astype(np.float32)
            b2 = np.float32(1.0) - b0 - b1
            output[0, ys, xs, :] = (
                p[:, 0, :] * b0[:, None]
                + p[:, 1, :] * b1[:, None]
                + p[:, 2, :] * b2[:, None]
            )
        return torch.from_numpy(output).to(attr.device)
