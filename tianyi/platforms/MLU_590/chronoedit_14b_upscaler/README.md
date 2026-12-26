# ChronoEdit 14B Upscaler LoRA on MLU590

[NVIDIA's upscaler](https://huggingface.co/nvidia/ChronoEdit-14B-Diffusers-Upscaler-Lora) edits a low-resolution image from a text instruction. The pipeline resizes the input to 384 × 256 with Lanczos, generates five frames at 768 × 512 and saves the last frame as a PNG.

## Inference

The [shared recipe](../../../models/chronoedit_14b_upscaler/config.json) downloads ChronoEdit 14B and the LoRA from Hugging Face. It fuses the adapter at scale 1 and runs 50 UniPC steps with guidance 5.

Example input · [bench-128.png](../../../models/chronoedit_14b_upscaler/bench-128.png)

```bash
bash tianyi/platforms/MLU_590/chronoedit_14b_upscaler/run.sh \
  --image /workspace/tianyi/models/chronoedit_14b_upscaler/bench-128.png \
  --prompt 'Sharpen the details of the wooden bench.' \
  --seed 42 --output /outputs/upscaled.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model chronoedit_14b_upscaler
```

[ImgEdit](../../../../evaluation/imgedit/README.md) scores the final frame of each of the 50 edits. The normalized Judge mean was **0.656** on MLU590 and **0.654** on A100.
