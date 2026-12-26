# Overlay Kontext LoRA on MLU590

Overlay uses FLUX.1 Kontext to place an object from a photo in a new scene.
The runner crops the input to a 512 × 512 square with Lanczos resampling
and adds `place it` to the instruction. The [A100 settings](../../../models/overlay_kontext_lora/config.json)
use 20 FlowMatch Euler steps and guidance 3.5.

## Inference

The first run downloads the [BF16 base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)
and the [Overlay weights](https://huggingface.co/ilkerzgi/Overlay-Kontext-Dev-LoRA/tree/5007cf5829cea5cad8ab4922633e320c1c2f0500).
Components move to the MLU as needed. The CPU approximates the initial
CUDA Philox noise.

Example input · [mug.png](../../../models/overlay_kontext_lora/mug.png)

```bash
bash tianyi/platforms/MLU_590/overlay_kontext_lora/run.sh \
  --image /workspace/tianyi/models/overlay_kontext_lora/mug.png \
  --prompt 'Place the mug on a wooden table near a window.' \
  --seed 42 --output /outputs/overlay_kontext_lora/desk.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model overlay_kontext_lora
```

[ImgEdit Judge](../../../../evaluation/imgedit/README.md) uses the original
instructions. Across 50 edits the mean was **3.07/5 (0.614)** on MLU590
and **3.22/5 (0.644)** on A100. Rescoring the A100 images on MLU590
gave 0.624, with dimension scores changing on 8 images.
