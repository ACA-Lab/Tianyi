# TRELLIS.2-4B on Ascend 910B

Generate a 512³ O-Voxel mesh with seed 42. The runner downloads [TRELLIS.2](https://huggingface.co/microsoft/TRELLIS.2-4B), the [structure decoder](https://huggingface.co/microsoft/TRELLIS-image-large) and [DINOv3](https://modelscope.cn/models/facebook/dinov3-vitl16-pretrain-lvd1689m).

```bash
bash tianyi/platforms/Ascend_910B/trellis2_4b/run.sh \
    --image /workspace/tianyi/models/trellis2_4b/mug.png \
    --output /outputs/geometry.npz
```

Measure Chamfer distance on the [GSO tableware view](../../../../evaluation/gso_ovoxel/).

```bash
python3 -m evaluation.gso_ovoxel.evaluate_ascend910b
```
