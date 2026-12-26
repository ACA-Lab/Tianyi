# Shakker FilmPortrait on MLU590

[FilmPortrait](https://huggingface.co/Shakker-Labs/FilmPortrait/blob/74f498f944141287e7a8e62c85c66ac85e7df34f/README.md)
is a FLUX.1-dev LoRA for low-saturation film photography. The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope
and the adapter from Hugging Face. The launcher appends the author's trigger phrase
`filmfotos, film grain, reversal film photography` to each prompt.

## Inference

The [author's settings](../../../models/shakker_film_portrait_author/config.json) fuse the LoRA at scale 0.9.
One MLU590 runs the BF16 pipeline at 768 × 1024 with 24 FlowMatch Euler steps
and guidance 3.5.

```sh
bash tianyi/platforms/MLU_590/shakker_film_portrait_author/run.sh \
    --prompt 'a street portrait at dusk in Tokyo' --seed 42 --output /outputs/film_portrait.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) uses the first 100 prompts and CPU seeds 42–141. It averages the single-object and two-object accuracies and writes the results to `outputs/shakker_film_portrait_author/geneval100-mlu590/`.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model shakker_film_portrait_author
```
