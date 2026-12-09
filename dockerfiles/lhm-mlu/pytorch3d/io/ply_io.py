"""Small PLY reader/writer matching the two PyTorch3D calls in LHM."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch

_DTYPES = {
    "char": "i1",
    "uchar": "u1",
    "int8": "i1",
    "uint8": "u1",
    "short": "i2",
    "ushort": "u2",
    "int16": "i2",
    "uint16": "u2",
    "int": "i4",
    "uint": "u4",
    "int32": "i4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


def _parse_header(payload: bytes):
    marker = b"end_header\r\n" if b"end_header\r\n" in payload else b"end_header\n"
    offset = payload.index(marker) + len(marker)
    lines = payload[:offset].decode("ascii").splitlines()
    fmt = next(line.split()[1] for line in lines if line.startswith("format "))
    elements = []
    current = None
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "element":
            current = {"name": parts[1], "count": int(parts[2]), "properties": []}
            elements.append(current)
        elif parts[0] == "property" and current is not None:
            if parts[1] == "list":
                current["properties"].append((parts[1], parts[2], parts[3], parts[4]))
            else:
                current["properties"].append((parts[1], parts[2]))
    return fmt, elements, offset


def load_ply(path, path_manager=None):
    payload = Path(path).read_bytes()
    fmt, elements, offset = _parse_header(payload)
    arrays = {}
    cursor = offset
    for element in elements:
        rows = []
        for _ in range(element["count"]):
            row = []
            for prop in element["properties"]:
                if prop[0] == "list":
                    _, count_type, item_type, _ = prop
                    dtype = (
                        np.dtype("<" + _DTYPES[count_type])
                        if fmt.endswith("little_endian")
                        else np.dtype(">" + _DTYPES[count_type])
                    )
                    count = int(
                        np.frombuffer(payload, dtype=dtype, count=1, offset=cursor)[0]
                    )
                    cursor += dtype.itemsize
                    item = (
                        np.dtype("<" + _DTYPES[item_type])
                        if fmt.endswith("little_endian")
                        else np.dtype(">" + _DTYPES[item_type])
                    )
                    data = np.frombuffer(
                        payload, dtype=item, count=count, offset=cursor
                    ).copy()
                    cursor += item.itemsize * count
                    row.append(data)
                else:
                    prop_type, _ = prop
                    dtype = (
                        np.dtype("<" + _DTYPES[prop_type])
                        if fmt.endswith("little_endian")
                        else np.dtype(">" + _DTYPES[prop_type])
                    )
                    row.append(
                        np.frombuffer(payload, dtype=dtype, count=1, offset=cursor)[
                            0
                        ].item()
                    )
                    cursor += dtype.itemsize
            rows.append(row)
        arrays[element["name"]] = rows
    vertex_rows = arrays.get("vertex", [])
    verts = np.asarray(
        [[row[0], row[1], row[2]] for row in vertex_rows], dtype=np.float32
    )
    face_rows = arrays.get("face", [])
    faces = []
    for row in face_rows:
        value = row[0]
        if isinstance(value, np.ndarray):
            faces.append(value.astype(np.int64))
        elif len(row) >= 3:
            faces.append(np.asarray(row[:3], dtype=np.int64))
    faces_array = (
        np.asarray(faces, dtype=np.int64) if faces else np.empty((0, 3), dtype=np.int64)
    )
    return torch.from_numpy(verts), torch.from_numpy(faces_array)


def save_ply(
    path,
    verts,
    faces=None,
    verts_normals=None,
    as_text=False,
    decimal_places=6,
    path_manager=None,
):
    verts_np = (
        verts.detach().cpu().numpy()
        if isinstance(verts, torch.Tensor)
        else np.asarray(verts)
    )
    normals_np = (
        None
        if verts_normals is None
        else (
            verts_normals.detach().cpu().numpy()
            if isinstance(verts_normals, torch.Tensor)
            else np.asarray(verts_normals)
        )
    )
    faces_np = (
        None
        if faces is None
        else (
            faces.detach().cpu().numpy()
            if isinstance(faces, torch.Tensor)
            else np.asarray(faces)
        )
    )
    properties = [("x", verts_np[:, 0]), ("y", verts_np[:, 1]), ("z", verts_np[:, 2])]
    if normals_np is not None:
        properties += [
            ("nx", normals_np[:, 0]),
            ("ny", normals_np[:, 1]),
            ("nz", normals_np[:, 2]),
        ]
    header = [
        "ply",
        "format ascii 1.0" if as_text else "format binary_little_endian 1.0",
        f"element vertex {len(verts_np)}",
    ]
    header += [f"property float {name}" for name, _ in properties]
    if faces_np is not None and len(faces_np):
        header += [
            f"element face {len(faces_np)}",
            "property list uchar int vertex_indices",
        ]
    header.append("end_header")
    with Path(path).open("wb") as stream:
        stream.write(("\n".join(header) + "\n").encode("ascii"))
        if as_text:
            for row in np.stack([values for _, values in properties], axis=1):
                stream.write(
                    (
                        " ".join(f"{float(v):.{decimal_places}f}" for v in row) + "\n"
                    ).encode("ascii")
                )
            if faces_np is not None:
                for face in faces_np:
                    stream.write(
                        (f"3 {int(face[0])} {int(face[1])} {int(face[2])}\n").encode(
                            "ascii"
                        )
                    )
        else:
            for row in np.stack([values for _, values in properties], axis=1):
                stream.write(struct.pack("<" + "f" * len(properties), *map(float, row)))
            if faces_np is not None:
                for face in faces_np:
                    stream.write(
                        struct.pack(
                            "<Biii", 3, int(face[0]), int(face[1]), int(face[2])
                        )
                    )
