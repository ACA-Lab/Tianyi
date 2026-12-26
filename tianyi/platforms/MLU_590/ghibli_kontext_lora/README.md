# Ghibli Kontext LoRA on MLU590

This FLUX.1 Kontext LoRA turns a source image into a hand-painted animation-style image. Inference resizes the RGB input to 1024 × 1024 and uses BF16, FlowMatch Euler with 24 steps, guidance 3.5, and a CPU seed. The pinned [LoRA](https://huggingface.co/Kontext-Style/Ghibli_lora/tree/84d8dc2bffcc6af507814c5b3c2e21cbb90438c0) and [Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33) download on first use.

## Inference

Example input · [portrait.jpg](../../../models/ghibli_kontext_lora/portrait.jpg)

```bash
tianyi/platforms/MLU_590/ghibli_kontext_lora/run.sh \
  --image /workspace/tianyi/models/ghibli_kontext_lora/portrait.jpg \
  --prompt 'Keep the expression and the pose.' \
  --seed 42 --output /outputs/ghibli.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model ghibli_kontext_lora
```

The 50 archived ImgEdit cases scored 0.690 on MLU590 and 0.674 on A100.
