# UltraShape on Ascend 910B

Refine a coarse mesh using a matching RGBA view. The first run downloads [UltraShape](https://huggingface.co/infinith/UltraShape) and [DINOv2](https://huggingface.co/facebook/dinov2-large).

```bash
tianyi/platforms/Ascend_910B/ultrashape/run.sh \
    --image /workspace/tianyi/models/ultrashape/cube-view-0.png \
    --coarse /workspace/tianyi/models/ultrashape/cube.glb --output /outputs/refined.glb
```

Evaluation builds the initial mesh with the [2,048-token baseline](https://huggingface.co/tencent/HY3D-Bench) and [Hunyuan3D VAE](https://huggingface.co/tencent/Hunyuan3D-2.1). It reports Chamfer distance before and after refinement on the same [HY3D-Bench object](https://huggingface.co/datasets/tencent/HY3D-Bench). Surface sampling and voxel shuffling use seed 42.

```bash
python3 -m evaluation.hy3d_mesh_refinement.evaluate_ascend910b --model ultrashape
```
