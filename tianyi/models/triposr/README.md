# TripoSR

Generate a vertex-colored mesh from a foreground RGBA image or an RGB image already composited onto gray. The launcher downloads the original model and DINO configuration from Hugging Face. The archived A100 route uses 8192-point renderer chunks and a 128³ marching-cubes grid. [Model card](https://huggingface.co/stabilityai/TripoSR) · [GSO evaluation](../../../evaluation/gso_triposr/)

Example input · [mug.png](mug.png)

```sh
bash scripts/run_a100.sh a100-cu124-triposr python -m tianyi.models.triposr.infer --image /workspace/tianyi/models/triposr/mug.png --output /outputs/mesh.obj
```
