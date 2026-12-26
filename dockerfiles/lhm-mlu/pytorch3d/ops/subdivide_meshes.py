"""One-level triangle midpoint subdivision using the PyTorch3D topology."""

from __future__ import annotations

import numpy as np
import torch

from pytorch3d.structures import Meshes


class SubdivideMeshes:
    def __init__(self, meshes):
        if not isinstance(meshes, Meshes) or len(meshes.faces_list()) != 1:
            raise ValueError("SubdivideMeshes expects one mesh")
        verts = meshes.verts_list()[0]
        faces = meshes.faces_list()[0].detach().cpu().numpy().astype(np.int64)
        unique_edges = meshes.edges_packed().detach().cpu().numpy().astype(np.int64)
        lookup = {
            tuple(map(int, edge)): index for index, edge in enumerate(unique_edges)
        }
        face_edges = np.asarray(
            [
                [
                    lookup[tuple(sorted((int(face[1]), int(face[2]))))],
                    lookup[tuple(sorted((int(face[0]), int(face[2]))))],
                    lookup[tuple(sorted((int(face[0]), int(face[1]))))],
                ]
                for face in faces
            ],
            dtype=np.int64,
        )
        original_count = verts.shape[0]
        midpoint_index = original_count + face_edges
        new_faces = np.concatenate(
            [
                np.stack(
                    [faces[:, 0], midpoint_index[:, 2], midpoint_index[:, 1]], axis=1
                ),
                np.stack(
                    [faces[:, 1], midpoint_index[:, 0], midpoint_index[:, 2]], axis=1
                ),
                np.stack(
                    [faces[:, 2], midpoint_index[:, 1], midpoint_index[:, 0]], axis=1
                ),
                np.stack(
                    [midpoint_index[:, 0], midpoint_index[:, 1], midpoint_index[:, 2]],
                    axis=1,
                ),
            ],
            axis=0,
        )
        self._verts = verts
        self._unique_edges = unique_edges
        self._subdivided_faces = torch.as_tensor(
            new_faces, dtype=torch.long, device=verts.device
        )

    def __call__(self, meshes, feats=None):
        if not isinstance(meshes, Meshes):
            raise TypeError("SubdivideMeshes input must be Meshes")
        if len(meshes.verts_list()) != 1:
            raise NotImplementedError("Expected one mesh per subdivision call")
        verts = meshes.verts_list()[0]
        device, dtype = verts.device, verts.dtype
        verts_cpu = verts.detach().cpu()
        edge_tensor = torch.as_tensor(self._unique_edges, dtype=torch.long)
        midpoints = (verts_cpu[edge_tensor[:, 0]] + verts_cpu[edge_tensor[:, 1]]) * 0.5
        new_verts = torch.cat([verts_cpu, midpoints], dim=0)
        combined = Meshes(
            new_verts.to(device=device, dtype=dtype)[None],
            self._subdivided_faces.to(device=device)[None],
        )
        if feats is None:
            return combined
        feature_device, feature_dtype = feats.device, feats.dtype
        feature = feats.detach().cpu()
        feature = feature[0] if feature.ndim == 3 and feature.shape[0] == 1 else feature
        feature_mid = (feature[edge_tensor[:, 0]] + feature[edge_tensor[:, 1]]) * 0.5
        return combined, torch.cat([feature, feature_mid], dim=0)[None].to(
            device=feature_device, dtype=feature_dtype
        )
