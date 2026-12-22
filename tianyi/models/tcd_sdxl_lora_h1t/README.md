# TCD SDXL LoRA

[TCD SDXL LoRA](https://huggingface.co/h1t/TCD-SDXL-LoRA/tree/81499fdd85015a3d54595bbdddb5fe29d449e103) reduces the number of denoising steps needed to generate images with SDXL Base 1.0. The [author’s example](https://huggingface.co/h1t/TCD-SDXL-LoRA/blob/81499fdd85015a3d54595bbdddb5fe29d449e103/README.md#text-to-image-generation) uses 4 TCD steps, guidance 0 and 1024 × 1024 output. Both runners fuse the LoRA into the FP16 base model and set `eta=0.3`.

## Inference

```bash
bash tianyi/models/tcd_sdxl_lora_h1t/run.sh --prompt 'a mountain village at sunrise, watercolor' --seed 42 --output /outputs/tcd_sdxl_lora_h1t/sample.png
```

## GenEval

The [100-prompt evaluation](../../../evaluation/geneval/README.md) scored **0.79375** on A100 with the [settings above](config.json).

```bash
python3 evaluation/geneval/evaluate.py --model tcd_sdxl_lora_h1t
```
