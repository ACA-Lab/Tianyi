# XLabs Anime LoRA on MLU590

[XLabs Anime](https://huggingface.co/XLabs-AI/flux-lora-collection/tree/9ddb42ad970b5d31f50ac02d223adea81413ba4c)
adds anime styling to FLUX.1-dev. This [preset](../../../models/xlabs_flux_anime_lora/config.json) follows the
[XLabs example](https://github.com/XLabs-AI/x-flux/blob/47495425dbed499be1e8e5a6e52628b07349cba2/README.md#lora-1)
with the BF16 base and `anime_lora.safetensors`. The sampler appends `, anime` to the prompt.

## Inference

Run from the repository root. The launcher downloads the base model from ModelScope
and the adapter from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/xlabs_flux_anime_lora/run.sh \
    --prompt 'A corgi in a house made of sushi' --seed 42 --output /outputs/corgi.png
```

## GenEval

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model xlabs_flux_anime_lora
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and seeds 42–141.
Both platforms use the XLabs LoRA weight 0.9 and generate 1024 × 1024 images in 25 steps
with guidance 4. The sampler starts classifier-free guidance at step index 5 with scale 3.5.
