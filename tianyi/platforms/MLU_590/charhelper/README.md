# CharHelper on MLU590

[CharHelper](https://huggingface.co/ManglerFTW/CharHelper/tree/35574ea3389f983e6b6acb664171b70f389b065b) uses Stable Diffusion to generate character illustrations from text. The launcher downloads the pinned Diffusers files from Hugging Face.

## Inference

The [sampling settings](../../../models/charhelper/config.json) generate a 512 × 512 image with 50 PNDM steps and guidance 7.5. The text encoder, UNet and VAE run in FP16 on one MLU590.

```bash
bash tianyi/platforms/MLU_590/charhelper/run.sh \
    --prompt 'a portrait of a botanist' --seed 42 --output /outputs/charhelper/sample.png
```

## GenEval

The [100-prompt run](../../../../evaluation/geneval/README.md) uses seeds 42–141. On MLU590, 52 of 80 single-object images and 0 of 20 two-object images passed. The mean category accuracy was **0.32500** on MLU590 and **0.31250** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model charhelper
```
