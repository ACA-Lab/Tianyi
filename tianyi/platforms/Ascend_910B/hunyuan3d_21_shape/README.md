# Hunyuan3D-2.1 Shape on Ascend 910B

Generate a mesh from the sample mug with [Hunyuan3D-2.1](https://huggingface.co/tencent/Hunyuan3D-2.1/tree/0b94677654c57bb9a6b6845cd7b704ccf551d327/hunyuan3d-dit-v2-1).

```sh
tianyi/platforms/Ascend_910B/hunyuan3d_21_shape/run.sh \
  --image /workspace/tianyi/models/hunyuan3d_21_shape/mug.png --output /outputs/mug.glb
python3 -m evaluation.gso_tableware.evaluate_ascend910b --model hunyuan3d_21_shape
```

On the [GSO tableware scan](../../../../evaluation/gso_tableware/), symmetric Chamfer-L1 was **0.030419** (A100 **0.030787**).
