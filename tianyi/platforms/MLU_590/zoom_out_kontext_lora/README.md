# Zoom Out Kontext LoRA on MLU590

This FLUX.1 Kontext LoRA extends the scene around an existing image. It fits the input to 512 × 512 with Lanczos and uses BF16, FlowMatch Euler with 20 steps, and guidance 3.5. The pinned [LoRA](https://huggingface.co/reverentelusarca/flux-kontext-zoom-out-lora/tree/e1129d8098e60a7b8be3b4bfb7186fdafe8bc4d6) and [Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33) download on first use.

## Inference

Example input · [castle.jpg](../../../models/zoom_out_kontext_lora/castle.jpg)

```bash
tianyi/platforms/MLU_590/zoom_out_kontext_lora/run.sh \
  --image /workspace/tianyi/models/zoom_out_kontext_lora/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/expanded.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model zoom_out_kontext_lora
```

The 50 archived ImgEdit cases scored 0.678 on MLU590 and 0.666 on A100.
