# Extract Clothes Kontext LoRA on MLU590

This FLUX.1 Kontext LoRA turns a garment in a photo into a product shot
on a plain background. The runner adds the extraction instruction to the
prompt and fits the source to 512 × 512 with a centered Lanczos crop.

## Inference

Run from the repository root to fetch
the [BF16 base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)
and the [LoRA](https://huggingface.co/ovi054/extract-clothes-kontext-dev-lora/tree/79e33dad7810f2618ff8801c982ba48bfbefe56b).
The [A100 settings](../../../models/extract_clothes_kontext_lora/config.json)
use 28 steps and guidance 3.5. The CPU approximates the first CUDA
Philox draw, and the MLU runs the model.

Example input · [mannequin.png](../../../models/extract_clothes_kontext_lora/mannequin.png)

```bash
bash tianyi/platforms/MLU_590/extract_clothes_kontext_lora/run.sh \
  --image /workspace/tianyi/models/extract_clothes_kontext_lora/mannequin.png \
  --prompt 'Show the yellow shirt on a plain white background.' \
  --seed 42 --output /outputs/extract_clothes_kontext_lora/garment.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model extract_clothes_kontext_lora
```

[ImgEdit Judge](../../../../evaluation/imgedit/README.md) scored all 50
edits using the original instructions. The mean was **2.18/5 (0.436)**
on MLU590 and **2.23/5 (0.446)** on A100. Rescoring the A100 images
on MLU590 gave 0.440.
