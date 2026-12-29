# Hunyuan3D-Omni on Ascend 910B

[Hunyuan3D-Omni](https://huggingface.co/tencent/Hunyuan3D-Omni/tree/70e803bfb4e127d534049d8ab8c8cb511780d485) uses an RGBA image and three box lengths. Divide each length by the longest side before passing it to `--bbox`.

```sh
tianyi/platforms/Ascend_910B/hunyuan3d_omni/run.sh \
  --image /workspace/tianyi/models/hunyuan3d_omni/input.png --bbox 0.95 0.95 1.0 --output /outputs/shape.glb
python3 -m evaluation.hy3d_omni_bbox.evaluate_ascend910b --model hunyuan3d_omni
```

The [HY3D-Bench test](../../../../evaluation/hy3d_omni_bbox/) takes the box from the reference mesh. Chamfer-L1 was **0.023866** on 910B and **0.024026** on A100.
