# ShapeLLM-Omni 3DVQVAE

3DVQVAE encodes an OBJ mesh as 64³ surface voxels and reconstructs it with an 8,192-entry codebook. Both platforms use FP32 input occupancy and the model's native FP32 and FP16 layers. [Published checkpoint](https://huggingface.co/yejunliang23/3DVQVAE/tree/32f548827d77c57bb5ea13e26375449133ebc218) · [Author source](https://github.com/JAMESYJL/ShapeLLM-Omni/tree/b8c6cc05174942cb51944e9b23af951c84fbdc61)

Use the shared C500 image, set `MUXI_RENDER_DEVICE` to the allocated render node and put the mesh in the launcher output directory. The checkpoint downloads from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/shape_3d_vqvae/run.sh \
  --mesh /outputs/mesh.obj --output /outputs/reconstruction.npz
```

The NPZ file contains the input and reconstructed occupancy grids and the token indices. The separate evaluator tests five fixed Google Scanned Objects. The archived mean voxel IoU was 0.843308 on C500 and 0.843317 on A100. [Dataset and evaluation](../../../../evaluation/gso_voxel/README.md)

```sh
python3 -m evaluation.gso_voxel.evaluate_MUXIC500
```
