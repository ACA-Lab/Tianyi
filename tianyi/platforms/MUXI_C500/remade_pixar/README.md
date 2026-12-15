# Remade Pixar on MetaX C500

This text-to-video evaluation applies the [Remade Pixar LoRA](https://huggingface.co/Remade-AI/Pixar) to [Wan2.1 T2V 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B). The [A100 adapter loader](../../../models/remade_wan_t2v.py) merges 400 matching pairs on CPU and skips 80 image-only pairs. The BF16 transformer fits on one C500.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the base model and LoRA. The [sampling configuration](../../../models/remade_pixar/config.json) uses 12 UniPC steps, guidance 6 and shift 5 to produce 33 frames at 480 × 320 and 8 fps.

```sh
bash tianyi/platforms/MUXI_C500/remade_pixar/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts with device seeds 42–56. The score averages 16 dimensions and covers text-to-video generation only.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model remade_pixar
```
