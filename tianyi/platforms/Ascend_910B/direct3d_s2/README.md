# Direct3D-S2 v1.1 on Ascend 910B

Reconstruct a PLY mesh from a front view with a transparent background. The runner downloads [Direct3D-S2](https://huggingface.co/wushuang98/Direct3D-S2/tree/8b04a8eddb7a56a0f4e89fe5f5b840c7d5610c00) and [DINOv2](https://github.com/facebookresearch/dinov2).

```bash
bash tianyi/platforms/Ascend_910B/direct3d_s2/run.sh --image /workspace/tianyi/models/direct3d_s2/mug.png --output /outputs/shape.ply
```

Measure Chamfer-L1 after rigid ICP alignment on the first [HY3D-Bench](https://huggingface.co/datasets/tencent/HY3D-Bench) test object in chunk 1263.

```bash
python3 -m evaluation.hy3d_test_object.evaluate_ascend910b --model direct3d_s2
```
