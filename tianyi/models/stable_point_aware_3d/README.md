# Stable Point Aware 3D

Reconstruct a textured GLB and a point cloud from an image on one A100. The launcher downloads the checkpoint, DINOv2 encoder and the OpenAI CLIP weights used by AlphaCLIP. Set `HF_TOKEN` to an account with access to the gated Stability AI model. Powered by Stability AI. [Model card](https://huggingface.co/stabilityai/stable-point-aware-3d)

## Inference

Use a cutout with an alpha channel, such as [mug.png](mug.png).
An RGB image alone leaves the entire background opaque.

```sh
bash scripts/run_a100.sh a100-cu124-spar3d python -m tianyi.models.stable_point_aware_3d.infer --image /workspace/tianyi/models/stable_point_aware_3d/mug.png --output /outputs/mesh.glb --points /outputs/points.ply
```

## Evaluation

The [GSO evaluation](../../../evaluation/gso_spar3d/) reconstructs one
tableware object from masked view 0 and compares it with the scan.

```sh
bash scripts/run_a100.sh a100-cu124-spar3d python -m evaluation.gso_spar3d.evaluate
```
