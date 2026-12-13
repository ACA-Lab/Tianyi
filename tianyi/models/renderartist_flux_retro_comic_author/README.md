# FLUX Retro Comic on A100

[This LoRA](https://huggingface.co/renderartist/retrocomicflux/tree/46f73222df6c97c9f56c3bef42a11979ba5d5aeb)
gives FLUX.1-dev the look of a vintage comic. Use `c0m1c, comic book panel` in a prompt to request the style.
The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face.

## Inference

The [shared settings](config.json) use BF16, 512 × 512 pixels,
20 DEIS steps at LoRA strength 0.8 and guidance 3.5. The A100 generates the initial noise
and runs the text encoders, transformer and VAE in turn.

```sh
bash tianyi/models/renderartist_flux_retro_comic_author/run.sh \
    --prompt 'c0m1c, comic book panel, a lighthouse above a stormy sea' --seed 42 --output /outputs/example.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts unchanged with seeds 42–141.
The score averages single-object and two-object accuracy.

```sh
python3 evaluation/geneval/evaluate.py --model renderartist_flux_retro_comic_author
```
