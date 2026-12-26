# VFusion3D on MLU590

VFusion3D reconstructs a colored OBJ mesh from a single RGB image. It runs in FP32 on one MLU590 and uses the original camera and a 128³ marching-cubes grid. [Meta checkpoint and license](https://huggingface.co/facebook/vfusion3d/tree/0aeeaaca12806a10d7ba326992f84b0922f41188)

Build the shared `tianyi:mlu590-comfyui` image from `dockerfiles/Dockerfile_MLU590`.

Example input · [mug.png](../../../models/vfusion3d/mug.png)

```sh
tianyi/platforms/MLU_590/vfusion3d/run.sh \
  --image /workspace/tianyi/models/vfusion3d/mug.png --output /outputs/mesh.obj
```

```sh
python3 evaluation/gso_vfusion/evaluate_MLU590.py --model vfusion3d
```

The evaluation downloads the same five GSO views and reference meshes as A100. It reports the mean bidirectional Chamfer-L1 distance after rigid ICP registration. [GSO5 evaluation](../../../../evaluation/gso_vfusion)
