# Kontext Chinese Ink on MLU590

Chinese Ink is an image-editing adapter for FLUX.1 Kontext that gives a source image the look of a Chinese ink painting. The BF16 runner fits inputs to 1024 × 1024 with Lanczos resampling and generates with 24 steps, guidance 3.5 and adapter weight 1. [LoRA](https://huggingface.co/Owen777/Kontext-Style-Loras/blob/c5ea0f0496e6bb8ddb23715b2c77ce9c171f14b2/Chinese_Ink_lora_weights.safetensors) · [Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

## Inference

The first run downloads the base and LoRA. The pipeline offloads inactive components to CPU.

Example input · [castle.jpg](../../../models/kontext_chinese_ink/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/kontext_chinese_ink/run.sh \
  --image /workspace/tianyi/models/kontext_chinese_ink/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/kontext_chinese_ink/sample.png
```

## Evaluation

ImgEdit runs 50 single-turn editing requests and reports the normalized mean Judge score. The archived MLU590 run scored **0.722** with the original Judge processor. [ImgEdit protocol](../../../../evaluation/imgedit/README.md)

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model kontext_chinese_ink
```

Edited images and Judge results go to `outputs/kontext_chinese_ink/imgedit50-mlu590/`.
