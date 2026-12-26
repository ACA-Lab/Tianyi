# ShapeLLM-Omni 3DVQVAE

The CUDA runner encodes an OBJ mesh as 64³ surface voxels and decodes it with the original 8,192-entry codebook. The input occupancy uses FP32 and the model uses its native mix of FP32 and FP16. It writes the input occupancy, reconstructed occupancy and token indices to NPZ. [Model code](https://github.com/JAMESYJL/ShapeLLM-Omni/tree/b8c6cc05174942cb51944e9b23af951c84fbdc61) · [Checkpoint](https://huggingface.co/yejunliang23/3DVQVAE/tree/32f548827d77c57bb5ea13e26375449133ebc218)

Example input · [cube.obj](cube.obj)

```bash
bash tianyi/models/shape_3d_vqvae/run.sh --mesh /workspace/tianyi/models/shape_3d_vqvae/cube.obj --output /outputs/reconstruction.npz
python3 -m evaluation.gso_voxel.evaluate
```

The five-mesh Google Scanned Objects run uses one A100 and Trimesh subdivision for surface voxelization. Mean occupancy IoU is **0.8433165521828577**. This score describes the five fixed meshes at voxel resolution. [Google Scanned Objects](https://app.gazebosim.org/GoogleResearch/fuel/collections/Google%20Scanned%20Objects)
