# Relighting Kontext LoRA v3 on MLU590

This FLUX.1 Kontext adapter changes the lighting in an existing image. The runner fits the RGB input to 512 × 512 with Lanczos and uses BF16, FlowMatch Euler with 20 steps, and guidance 3.5. The pinned [LoRA](https://huggingface.co/kontext-community/relighting-kontext-dev-lora-v3/tree/8da7b17cb6b6e51be970b038d10e96a2539d7bd3) and [Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33) download on first use.

## Inference

Example input · [portrait.jpg](../../../models/relighting_kontext_lora_v3/portrait.jpg)

```bash
tianyi/platforms/MLU_590/relighting_kontext_lora_v3/run.sh \
  --image /workspace/tianyi/models/relighting_kontext_lora_v3/portrait.jpg \
  --prompt 'Light the face with soft daylight from the left.' \
  --seed 42 --output /outputs/relit.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model relighting_kontext_lora_v3
```

The 50 archived ImgEdit cases scored 0.686 on MLU590 and 0.700 on A100.
