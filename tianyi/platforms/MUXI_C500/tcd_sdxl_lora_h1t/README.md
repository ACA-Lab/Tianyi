# TCD-SDXL LoRA on MetaX C500

TCD-SDXL is a LoRA that lets SDXL generate an image in four denoising
steps. The runner downloads [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b)
and the [TCD adapter](https://huggingface.co/h1t/TCD-SDXL-LoRA/tree/81499fdd85015a3d54595bbdddb5fe29d449e103)
from Hugging Face and fuses the adapter into the U-Net.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the assigned render node. Run from the
repository root.

```bash
bash tianyi/platforms/MUXI_C500/tcd_sdxl_lora_h1t/run.sh \
  --prompt 'a watercolor painting of a coastal village' --seed 42 \
  --output /outputs/tcd_sdxl_lora_h1t/village.png
```

The [author's text-to-image recipe](https://huggingface.co/h1t/TCD-SDXL-LoRA/blob/81499fdd85015a3d54595bbdddb5fe29d449e103/README.md#text-to-image-generation)
uses the TCD scheduler with guidance 0 and eta 0.3. The model runs in
FP16 and the VAE decodes in FP32.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one 512 × 512
image for each of the 553 prompts with device seeds 42–594. It averages
the six category accuracies.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model tcd_sdxl_lora_h1t --full
```

Results are saved in `outputs/tcd_sdxl_lora_h1t/geneval553_muxic500/`.
Add `--score-only` to reuse these images.
