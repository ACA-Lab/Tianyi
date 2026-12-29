# Hunyuan3D-2mini Turbo on Ascend 910B

Run the [five-step model](https://huggingface.co/tencent/Hunyuan3D-2mini/tree/f90a0f7df7d5e6f71109cf333f6a95a0ae3194a6) on the sample mug, then score the HY3D-Bench test object.

```sh
tianyi/platforms/Ascend_910B/hunyuan3d_2mini_turbo/run.sh \
  --image /workspace/tianyi/models/hunyuan3d_2mini_turbo/mug.png --output /outputs/mug.glb
python3 -m evaluation.hy3d_test_object.evaluate_ascend910b --model hunyuan3d_2mini_turbo
```

On the [HY3D-Bench test object](https://huggingface.co/datasets/tencent/HY3D-Bench/tree/61bf79ec51ea70a98a2ce1bba49240781ca6f4d0/full/test), the normalized symmetric Chamfer distance was **0.024348** (A100 **0.024810**).
