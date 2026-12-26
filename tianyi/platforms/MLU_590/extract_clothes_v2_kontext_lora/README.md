# Extract Clothes Kontext LoRA V2 on MLU590

This FLUX.1 Kontext LoRA isolates a garment on a plain background. Name one garment in the prompt. The runner uses a 512 × 512 Lanczos crop, BF16, 20 FlowMatch Euler steps, and guidance 3.5. The pinned [LoRA](https://huggingface.co/Tagbliton/kontext_extract_clothes_lora/tree/0b2dad5a4d473bac7f3769c0710f01f094b94558) and [Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33) download on first use.

## Inference

Example input · [mannequin.png](../../../models/extract_clothes_v2_kontext_lora/mannequin.png)

```bash
tianyi/platforms/MLU_590/extract_clothes_v2_kontext_lora/run.sh \
  --image /workspace/tianyi/models/extract_clothes_v2_kontext_lora/mannequin.png \
  --prompt 'Show the yellow shirt on a plain white background.' \
  --seed 42 --output /outputs/shirt.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model extract_clothes_v2_kontext_lora
```

The 50 archived ImgEdit cases scored 0.726 on MLU590 and 0.734 on A100.
