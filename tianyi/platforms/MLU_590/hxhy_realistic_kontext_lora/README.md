# HXHY Realistic Kontext LoRA 1.5 on MLU590

HXHY is a FLUX.1 Kontext LoRA for turning illustrations into realistic images. The runner crops the left third of the input and fits it to 512 × 512 with Lanczos, matching the A100 recipe. It uses BF16, FlowMatch Euler with 20 steps, and guidance 3.5. The [author's LoRA](https://huggingface.co/xiaolxl/HXHY-Asian-style-realism-Realistic-KontextLoRA/tree/1d56c3a1ab87ee09de8a9860c85c58f5eb3559e4) and the pinned [Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33) download on first use.

## Inference

Example input · [sailboat-panels.png](../../../models/hxhy_realistic_kontext_lora/sailboat-panels.png)

```bash
tianyi/platforms/MLU_590/hxhy_realistic_kontext_lora/run.sh \
  --image /workspace/tianyi/models/hxhy_realistic_kontext_lora/sailboat-panels.png \
  --prompt 'A photograph of a small sailboat on a mountain lake.' \
  --seed 42 --output /outputs/realistic.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model hxhy_realistic_kontext_lora
```

Evaluation uses the same 50 ImgEdit instructions as A100. The archived ImgEdit Judge mean is 0.588 on MLU590 and 0.574 on A100.
