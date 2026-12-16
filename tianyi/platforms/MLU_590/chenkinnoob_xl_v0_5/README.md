# ChenkinNoob XL v0.5 on MLU590

[ChenkinNoob XL v0.5](https://huggingface.co/ChenkinLab/ChenkinNoob-XL-V0.5/tree/2912f4675d7a07eace98725dd93e382330c30a72) is an SDXL text-to-image checkpoint. The [A100 settings](../../../models/chenkinnoob_xl_v0_5/config.json) use 28 Euler steps, guidance 5.5 and the negative prompt `low quality, blurry, watermark, text` at 1024 × 1024.

## Inference

Run from the repository root in the shared MLU590 image. The loader downloads the checkpoint and SDXL configuration from Hugging Face. The MLU runs the UNet in FP16 and keeps the VAE's FP32 decoding path. Initial noise uses the [shared A100 tables](../chronoedit_14b/README.md#inference).

```sh
bash tianyi/platforms/MLU_590/chenkinnoob_xl_v0_5/run.sh \
    --prompt 'a greenhouse full of orchids' --seed 42 \
    --output /outputs/chenkinnoob_xl_v0_5/orchids.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and seeds 42–141. The CPU detector scored **0.46875** on MLU590 images and **0.45625** on A100 images.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model chenkinnoob_xl_v0_5
```
