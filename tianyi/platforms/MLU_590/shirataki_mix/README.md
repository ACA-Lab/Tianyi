# ShiratakiMix on MLU590

[ShiratakiMix](https://huggingface.co/Vsukiyaki/ShiratakiMix/tree/f79593d5456cfab34e3550f630fd65ead8687bcf) is a Stable Diffusion model for illustrated images. The [A100 configuration](../../../models/shirataki_mix/config.json) uses 25 PNDM steps, guidance 7.5 and the negative prompt `low quality, blurry, malformed anatomy` at 512 × 512.

## Inference

Run from the repository root in the shared MLU590 image. The loader downloads the original PyTorch BIN weights from Hugging Face. The FP16 pipeline uses the [shared A100 tables](../chronoedit_14b/README.md#inference) for initial noise. PNDM evaluates the UNet twice during startup, so the 25-step run makes 26 UNet calls.

```sh
bash tianyi/platforms/MLU_590/shirataki_mix/run.sh \
    --prompt 'a hillside covered in wildflowers' --seed 42 \
    --output /outputs/shirataki_mix/hillside.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs 100 prompts with seeds 42–141. The CPU detector scored **0.575** on MLU590 images and **0.56875** on A100 images.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model shirataki_mix
```
