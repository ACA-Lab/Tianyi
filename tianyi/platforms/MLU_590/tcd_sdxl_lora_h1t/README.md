# TCD SDXL LoRA on MLU590

[TCD SDXL LoRA](https://huggingface.co/h1t/TCD-SDXL-LoRA) reduces the number of denoising steps needed to generate images with SDXL Base 1.0. The MLU590 runner shares the [checkpoint and sampling settings](../../../models/tcd_sdxl_lora_h1t/config.json) with A100. It generates 1024 × 1024 images with 4 TCD steps and guidance 0. Both runners fuse the LoRA into the FP16 base model and set `eta=0.3`.

## Inference

Run from the repository root. The first launch downloads SDXL and the adapter from Hugging Face. To match the A100 noise at all four steps, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host.

```bash
bash tianyi/platforms/MLU_590/tcd_sdxl_lora_h1t/run.sh \
    --prompt 'a mountain village at sunrise, watercolor' --seed 42 \
    --output /outputs/tcd_sdxl_lora_h1t/sample.png
```

## GenEval

The [evaluator](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The mean of the single-object and two-object accuracy rates was **0.79375** on MLU590 and **0.79375** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model tcd_sdxl_lora_h1t
```
