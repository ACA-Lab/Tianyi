# Hunyuan3D-2mv on Ascend 910B

[Hunyuan3D-2mv](https://huggingface.co/tencent/Hunyuan3D-2mv/tree/3a761b539b29fe4ff64714813aa9560fd66f5de0) uses front, left and back views of the same object.

```sh
views=/workspace/tianyi/models/hunyuan3d_2mv
tianyi/platforms/Ascend_910B/hunyuan3d_2mv/run.sh \
  --front "$views/mug.png" --left "$views/mug-left.png" --back "$views/mug-back.png" --output /outputs/mug.glb
python3 -m evaluation.hy3d_test_object.evaluate_ascend910b --model hunyuan3d_2mv
```

On the [HY3D-Bench test object](https://huggingface.co/datasets/tencent/HY3D-Bench/tree/61bf79ec51ea70a98a2ce1bba49240781ca6f4d0/full/test), the normalized symmetric Chamfer distance was **0.023449** (A100 **0.023266**).
