# Zero-1-to-3

Generate a novel view from an image and a relative camera position. The native DDIM sampler uses the released 105,000-step checkpoint and OpenAI CLIP ViT-L/14. [Model weights](https://huggingface.co/cvlab/zero123-weights) · [GSO evaluation](../../../evaluation/gso_zero123/)

```sh
bash scripts/run_a100.sh a100-cu124-zero123 python -m tianyi.models.zero123.infer --image /workspace/docs/examples/mug.png --azimuth 90 --output /outputs/zero123.png
```
