# Animagine XL on MLU590

[Animagine XL](https://huggingface.co/Linaqruf/animagine-xl/tree/991b729cc4ff8f9678bb60277587814eed9c9e4f) is an SDXL model for anime illustrations.
The first run downloads the FP16 Diffusers components from Hugging Face.

## Inference

The [preset](../../../models/animagine_xl_euler_a/config.json) uses the author's negative prompt,
50 Euler ancestral steps and guidance 12. The SDXL size conditioning describes
a 4096 × 4096 source and a 1024 × 1024 target. Output images are 1024 × 1024.

```sh
bash tianyi/platforms/MLU_590/animagine_xl_euler_a/run.sh --prompt 'masterpiece, best quality, a tree, blue sky, clouds' --seed 42 --output /outputs/animagine.png
```

## GenEval

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and seeds 42–141.
Both platforms draw the initial and ancestral noise with a CPU generator.
GenEval uses the original prompts without any style tags.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model animagine_xl_euler_a
```
