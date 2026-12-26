# Hunyuan3D-2.1 shape generation on MetaX C500

Hunyuan3D-2.1 reconstructs an untextured mesh from a single image. The
runner downloads the [FP16 shape weights](https://huggingface.co/tencent/Hunyuan3D-2.1/tree/0b94677654c57bb9a6b6845cd7b704ccf551d327/hunyuan3d-dit-v2-1)
and uses the [A100 configuration](../../../models/hunyuan3d_21_shape/config.json)
with seed 42, 50 steps, guidance 5 and octree resolution 384.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. To match A100
rounding when sampling the initial noise, export the lookup table once
on an A100.

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.pyramid_flow_sd3.capture_trig
```

Copy `outputs/a100-trig.npz` to the C500 host's `outputs/` directory.

Example input · [mug.png](../../../models/hunyuan3d_21_shape/mug.png)

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/hunyuan3d_21_shape/run.sh \
  --image /workspace/tianyi/models/hunyuan3d_21_shape/mug.png \
  --output /outputs/shape.glb
```

## Evaluation

Keep `TIANYI_ASSET_DIR` set. The [GSO evaluator](../../../../evaluation/gso_tableware/README.md)
downloads the tableware image, foreground mask and reference mesh.
It measures symmetric Chamfer distance on this single object.

```sh
python3 -m evaluation.gso_tableware.evaluate_MUXIC500 --model hunyuan3d_21_shape
```
