# MeinaMix v11 on MLU590

[MeinaMix v11](https://huggingface.co/Meina/MeinaMix_V11/tree/2db85a2712983313dfe3e251f81e0023d775ee0a) is a Stable Diffusion checkpoint for anime-style images. The launcher downloads the pinned Diffusers files from Hugging Face.

## Inference

The [sampling settings](../../../models/meina_mix_v11/config.json) generate a 512 × 512 image with 50 PNDM steps and guidance 7.5. The text encoder, UNet and VAE run in FP16 on one MLU590.

```bash
bash tianyi/platforms/MLU_590/meina_mix_v11/run.sh \
    --prompt 'a girl in a raincoat under cherry blossoms' --seed 42 --output /outputs/meina_mix_v11/sample.png
```

## GenEval

The [100-prompt run](../../../../evaluation/geneval/README.md) uses seeds 42–141. On MLU590, 78 of 80 single-object images and 10 of 20 two-object images passed. The mean category accuracy was **0.73750** on MLU590 and **0.73125** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model meina_mix_v11
```
