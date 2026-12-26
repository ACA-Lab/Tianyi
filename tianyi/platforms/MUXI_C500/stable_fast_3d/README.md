# Stable Fast 3D on MetaX C500

Powered by Stability AI. Stable Fast 3D turns a foreground image into
a textured 3D mesh. The [A100 pipeline](../../../models/stable_fast_3d/infer.py)
runs on C500 with BF16 autocast. The shared image builds the authors'
CPU extensions for UV unwrapping and texture baking.

## Inference

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the assigned
render node. Request access to [Stable Fast 3D](https://huggingface.co/stabilityai/stable-fast-3d)
and set `HF_TOKEN` for that account. The launcher downloads the checkpoint
and [DINOv2 Large](https://huggingface.co/facebook/dinov2-large).
See the [Community License and attribution](../../../../dockerfiles/stable-fast-3d/).

The GLB contains vertex normals and a 512-pixel texture.

Example input · [mug.png](../../../models/stable_fast_3d/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/stable_fast_3d/run.sh \
  --image /workspace/tianyi/models/stable_fast_3d/mug.png --output /outputs/object.glb
```

## Evaluation

The [GSO10 evaluation](../../../../evaluation/gso_sf3d/README.md) reconstructs
ten objects from view 0 and measures the mean Chamfer distance to the
original scans. Lower is better.

```sh
python3 -m evaluation.gso_sf3d.evaluate_MUXIC500 --model stable_fast_3d
```
