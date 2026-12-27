# Stable Fast 3D on Ascend 910B

Powered by Stability AI. [License and attribution](../../../../dockerfiles/stable-fast-3d/)

Request access to [Stable Fast 3D](https://huggingface.co/stabilityai/stable-fast-3d) and sign in to Hugging Face. The runner downloads the checkpoint and [DINOv2](https://huggingface.co/facebook/dinov2-large). Use an RGBA image with a foreground mask.

```bash
bash tianyi/platforms/Ascend_910B/stable_fast_3d/run.sh --image /workspace/tianyi/models/stable_fast_3d/mug.png --output /outputs/mug.glb
```

The [GSO evaluation](../../../../evaluation/gso_sf3d/) downloads ten views and their reference meshes. Mean Chamfer distance was 0.05362 on 910B and 0.05372 on A100.

```bash
bash tianyi/platforms/Ascend_910B/stable_fast_3d/run.sh --evaluate --model stable_fast_3d --output-dir /outputs/gso_sf3d
```
