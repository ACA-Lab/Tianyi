"""Minimal mesh container with area-weighted packed vertex normals."""

from __future__ import annotations

import torch


class Meshes:
    def __init__(self, verts, faces):
        if verts.ndim == 2:
            verts = verts.unsqueeze(0)
        if faces.ndim == 2:
            faces = faces.unsqueeze(0)
        self._verts = [verts[index] for index in range(verts.shape[0])]
        self._faces = [
            faces[index].to(dtype=torch.long, device=verts.device)
            for index in range(faces.shape[0])
        ]

    def verts_list(self):
        return list(self._verts)

    def faces_list(self):
        return list(self._faces)

    def verts_packed(self):
        return torch.cat(self._verts, dim=0)

    def verts_padded(self):
        count = max(item.shape[0] for item in self._verts)
        padded = []
        for verts in self._verts:
            if verts.shape[0] < count:
                fill = verts.new_zeros((count - verts.shape[0], verts.shape[1]))
                verts = torch.cat([verts, fill], dim=0)
            padded.append(verts)
        return torch.stack(padded, dim=0)

    def __len__(self):
        return len(self._verts)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return Meshes(
                torch.stack(self._verts[index], dim=0),
                torch.stack(self._faces[index], dim=0),
            )
        return Meshes(self._verts[index][None], self._faces[index][None])

    def edges_packed(self):
        edges = torch.cat(
            [
                self.faces_packed()[:, [0, 1]],
                self.faces_packed()[:, [1, 2]],
                self.faces_packed()[:, [2, 0]],
            ],
            dim=0,
        )
        return torch.unique(torch.sort(edges, dim=1).values, dim=0, sorted=True)

    def faces_packed_to_edges_packed(self):
        edges = self.edges_packed()
        lookup = {
            tuple(map(int, edge.tolist())): index for index, edge in enumerate(edges)
        }
        mapping = []
        for face in self.faces_packed().detach().cpu().tolist():
            local = []
            for pair in ((face[1], face[2]), (face[0], face[2]), (face[0], face[1])):
                local.append(lookup[tuple(sorted(pair))])
            mapping.append(local)
        return torch.tensor(
            mapping, dtype=torch.long, device=self.faces_packed().device
        )

    def faces_packed(self):
        packed = []
        offset = 0
        for verts, faces in zip(self._verts, self._faces):
            packed.append(faces + offset)
            offset += verts.shape[0]
        return torch.cat(packed, dim=0)

    def verts_normals_packed(self):
        all_normals = []
        for verts, faces in zip(self._verts, self._faces):
            device = verts.device
            work = verts.detach().to(device="cpu", dtype=torch.float64)
            triangles = work[faces.detach().cpu().long()]
            face_normals = torch.linalg.cross(
                triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
            )
            normals = torch.zeros_like(work)
            for corner in range(3):
                normals.index_add_(
                    0, faces.detach().cpu().long()[:, corner], face_normals
                )
            normals = normals / normals.norm(dim=-1, keepdim=True).clamp_min(1e-20)
            all_normals.append(normals.to(device=device, dtype=verts.dtype))
        return torch.cat(all_normals, dim=0)
