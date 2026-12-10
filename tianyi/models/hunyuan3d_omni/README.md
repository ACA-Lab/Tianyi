# Hunyuan3D-Omni

The A100 entry point takes an RGBA image and normalized bounding-box extents. The archived run used seed 42, 12 Euler steps, guidance 4.5, and an octree resolution of 256. [Checkpoint and license](https://huggingface.co/tencent/Hunyuan3D-Omni/tree/70e803bfb4e127d534049d8ab8c8cb511780d485)

Example input · [input.png](input.png)

```sh
bash tianyi/models/hunyuan3d_omni/run.sh --image /workspace/tianyi/models/hunyuan3d_omni/input.png --bbox 0.95 0.95 1.0 --output /outputs/shape.glb
python3 evaluation/hy3d_omni_bbox/evaluate.py --model hunyuan3d_omni
```

The single-object result was **0.024026319958431304** Chamfer-L1. In this evaluation the ground-truth mesh supplies the bounding-box condition. [Evaluation protocol](../../../evaluation/hy3d_omni_bbox/README.md)
