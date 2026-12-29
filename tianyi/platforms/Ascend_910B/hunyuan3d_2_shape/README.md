# Hunyuan3D-2 Shape on Ascend 910B

Generate a mesh from the sample mug with [Hunyuan3D-2](https://huggingface.co/tencent/Hunyuan3D-2/tree/9cd649ba6913f7a852e3286bad86bfa9a2d83dcf/hunyuan3d-dit-v2-0).

```sh
tianyi/platforms/Ascend_910B/hunyuan3d_2_shape/run.sh \
  --image /workspace/tianyi/models/hunyuan3d_2_shape/mug.png --output /outputs/mug.glb
python3 -m evaluation.gso_tableware.evaluate_ascend910b --model hunyuan3d_2_shape
```

On the [GSO tableware scan](../../../../evaluation/gso_tableware/), symmetric Chamfer-L1 was **0.017154** (A100 **0.017186**).
