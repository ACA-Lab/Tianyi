# Pixal3D

Generate a PBR-textured GLB from a single image. Use an image with a prepared foreground or alpha channel. The archived GPU route uses 1024 resolution, a 0.2-radian camera field of view and eight steps for each of the three sampling stages. [Model card](https://huggingface.co/TencentARC/Pixal3D) · [GSO evaluation](../../../evaluation/gso_pixal3d/)

Example input · [mug.png](mug.png)

```sh
bash scripts/run_a100.sh a100-cu124-pixal3d python -m tianyi.models.pixal3d.infer --image /workspace/tianyi/models/pixal3d/mug.png --output /outputs/pixal3d.glb
```
