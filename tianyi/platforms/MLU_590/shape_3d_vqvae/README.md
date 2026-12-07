# ShapeLLM-Omni 3DVQVAE on MLU590

3DVQVAE encodes and reconstructs the surface of an OBJ mesh on a 64³ voxel grid. Both platforms use the same FP32 checkpoint, 8,192-entry codebook and Trimesh subdivision. The NPZ contains the input and reconstructed occupancy grids and the codebook indices. [Model and weights](../../../models/shape_3d_vqvae/README.md)

```sh
bash tianyi/platforms/MLU_590/shape_3d_vqvae/run.sh \
    --mesh /outputs/mesh.obj --output /outputs/reconstruction.npz
```

The evaluator downloads five fixed Google Scanned Objects meshes and reports occupancy IoU and voxel-center Chamfer distance.

```sh
python3 evaluation/gso_voxel/evaluate_MLU590.py --model shape_3d_vqvae
```
