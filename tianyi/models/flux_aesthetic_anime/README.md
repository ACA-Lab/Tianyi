# FLUX Aesthetic Anime

This LoRA gives FLUX.1-dev images an anime illustration style. It runs at
strength 1.0 and takes a plain prompt without a trigger word.

## Inference

The launcher fetches FLUX.1-dev from ModelScope and the [LoRA](https://huggingface.co/dataautogpt3/FLUX-AestheticAnime/tree/ba98f43cf0059dc67ce2b1a7e718458bd74b9513)
from Hugging Face. It generates a 512 × 512 image in BF16 with 20 steps,
guidance 3.5 and a maximum text length of 256 tokens.

```bash
bash tianyi/models/flux_aesthetic_anime/run.sh \
    --prompt 'a hilltop town under pink evening clouds' --seed 42 --output /outputs/flux_aesthetic_anime.png
```

## Evaluation

[GenEval](../../../evaluation/geneval) uses the first 100 prompts and seeds
42–141 with a CPU generator. For the paired comparison, add `--generate-only`
and score both image sets with the same MLU590 detector. On the MLU_590
branch, pass `--score-only outputs/flux_aesthetic_anime/geneval100` to
`python3 evaluation/geneval/evaluate_MLU590.py --model flux_aesthetic_anime`.

```bash
python3 evaluation/geneval/evaluate.py --model flux_aesthetic_anime
```
