# LogoRedmond V2 on MLU590

[LogoRedmond V2](https://huggingface.co/artificialguybr/LogoRedmond-LogoLoraForSDXL-V2/tree/9ac7f809201877d5dd82e2fb6b6932f28bb41378) is an SDXL LoRA for logo design. The [A100 settings](../../../models/logo_redmond_v2/config.json) use the adapter at scale 1, 20 Euler steps and guidance 5. Each prompt produces a 512 × 512 image.

## Inference

The first run downloads SDXL 1.0 from [ModelScope](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) and the LoRA from Hugging Face. The FP16 pipeline runs on one MLU. Initial noise uses the [shared A100 tables](../chronoedit_14b/README.md#inference).

Run from the repository root with the shared MLU590 image.

```sh
bash tianyi/platforms/MLU_590/logo_redmond_v2/run.sh \
    --prompt 'a simple fox logo' --seed 42 --output /outputs/logo_redmond_v2/fox.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds 42–141. The CPU detector scored **0.525** on MLU590 images and **0.550** on A100 images.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model logo_redmond_v2
```
