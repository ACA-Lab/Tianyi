# HY3D-Bench 2048 on Ascend 910B

The runner downloads the [2,048-token model](https://huggingface.co/tencent/HY3D-Bench/tree/01b29de156643f9f84cc4bdc94ff0681f54b5755/token2048), [VAE](https://huggingface.co/tencent/Hunyuan3D-2.1/tree/0b94677654c57bb9a6b6845cd7b704ccf551d327/hunyuan3d-vae-v2-1) and [DINOv2](https://huggingface.co/facebook/dinov2-large/tree/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c) and reconstructs a mesh in 12 steps.

```sh
tianyi/platforms/Ascend_910B/hy3d_bench_2048/run.sh \
  --image /workspace/tianyi/models/hy3d_bench_2048/mug.png --output /outputs/mug.glb
python3 -m evaluation.hy3d_test_object.evaluate_ascend910b --model hy3d_bench_2048
```

On the front view of the [HY3D-Bench test object](https://huggingface.co/datasets/tencent/HY3D-Bench/tree/61bf79ec51ea70a98a2ce1bba49240781ca6f4d0/full/test), the normalized symmetric Chamfer distance was **0.023754** (A100 **0.023751**).
