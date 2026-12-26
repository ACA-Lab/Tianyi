# TryOn7 Kontext LoRA on MLU590

TryOn7 is a FLUX.1 Kontext adapter for virtual try-on. The benchmark runner fits the RGB source to 512 × 768 with Lanczos and uses BF16, 20 FlowMatch Euler steps, and guidance 3.5. The pinned [LoRA](https://huggingface.co/xuminglong/kontext-tryon7/tree/11c4a2fa9eb82acad8005aa8c1d6e1c5c13adc3d) and [Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33) download on first use.

## Inference

Example input · [outfit-board.png](../../../models/tryon7_kontext_lora/outfit-board.png)

```bash
tianyi/platforms/MLU_590/tryon7_kontext_lora/run.sh \
  --image /workspace/tianyi/models/tryon7_kontext_lora/outfit-board.png \
  --prompt 'Put the reference outfit on the person.' \
  --seed 42 --output /outputs/tryon.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model tryon7_kontext_lora
```

The 50 archived ImgEdit cases scored 0.650 on MLU590 and 0.662 on A100.
