# VFusion3D

Generate a colored OBJ mesh on one A100 from a 512 × 512 RGB input. The archived inference used the demo camera and a 128³ marching-cubes grid. [Meta checkpoint](https://huggingface.co/facebook/vfusion3d/tree/0aeeaaca12806a10d7ba326992f84b0922f41188) · [Model license](https://huggingface.co/facebook/vfusion3d/blob/0aeeaaca12806a10d7ba326992f84b0922f41188/LICENSE)

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/vfusion3d/run.sh --image /workspace/tianyi/models/vfusion3d/mug.png --output /outputs/mesh.obj
python3 evaluation/gso_vfusion/evaluate.py --model vfusion3d
```

Mean symmetric Chamfer-L1 was **0.03296748785913492** on five GSO scans. [GSO5 protocol](../../../evaluation/gso_vfusion/README.md)
