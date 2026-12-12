# DGSpitzer Art Diffusion on MLU590

[DGSpitzer Art Diffusion](https://huggingface.co/DGSpitzer/DGSpitzer-Art-Diffusion/tree/a58069e63fe8c5d7645dea306d20061e9f8854ff)
is a Vintedois Diffusion fine-tune for paintings, sketches and game concept
art. Use words such as `landscape` or `outline` to choose a style.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The launcher downloads the weights from Hugging Face and loads them in FP16.
The [A100 settings](../../../models/dgspitzer_art_diffusion/config.json)
use Euler A, 20 steps, guidance 7, 704 × 704 output and the author's
negative prompt. The model runs on MLU590 with CPU-generated noise.

```sh
bash tianyi/platforms/MLU_590/dgspitzer_art_diffusion/run.sh \
    --prompt 'landscape painting of a lighthouse at dusk' \
    --seed 42 --output /outputs/lighthouse.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model dgspitzer_art_diffusion
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
