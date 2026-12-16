# StickersRedmond on MLU590

[StickersRedmond](https://huggingface.co/artificialguybr/StickersRedmond/tree/014e8d6a07421c1f9f29c5f8c9ab91a31bb36ec6) is an SDXL LoRA for sticker illustrations. The [A100 configuration](../../../models/stickers_redmond/config.json) uses the adapter at scale 1, 20 Euler steps and guidance 5. Each prompt produces a 512 × 512 image.

## Inference

Run from the repository root in the shared MLU590 image. The loader downloads [SDXL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) from ModelScope and the LoRA from Hugging Face. The FP16 pipeline runs on one MLU. Initial noise uses the [shared A100 tables](../chronoedit_14b/README.md#inference).

```sh
bash tianyi/platforms/MLU_590/stickers_redmond/run.sh \
    --prompt 'a sticker of a red bicycle' --seed 42 --output /outputs/stickers_redmond/bicycle.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs 100 prompts with seeds 42–141. The CPU detector scored **0.29375** on MLU590 images and **0.30000** on A100 images.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model stickers_redmond
```
