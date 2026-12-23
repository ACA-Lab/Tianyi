# DGSpitzer Art Diffusion

[DGSpitzer Art Diffusion](https://huggingface.co/DGSpitzer/DGSpitzer-Art-Diffusion/tree/a58069e63fe8c5d7645dea306d20061e9f8854ff)
is a fine-tune of Vintedois Diffusion trained on the artist's own paintings
and game concept art. Try `outline`, `sketch` or `landscape` in the prompt
to select a style.

## Inference

Run from the repository root. The launcher downloads the Diffusers weights
from Hugging Face and loads them in FP16. The [configuration](config.json)
follows the author's Euler A example with 20 steps, guidance 7, 704 × 704
output and the recommended negative prompt. A CPU generator supplies the
initial noise and the noise at each sampling step.

```sh
bash tianyi/models/dgspitzer_art_diffusion/run.sh \
    --prompt 'landscape painting of a lighthouse at dusk' \
    --seed 42 --output /outputs/lighthouse.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate.py --model dgspitzer_art_diffusion
```

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The score averages the accuracies on 80
single-object and 20 two-object prompts.
