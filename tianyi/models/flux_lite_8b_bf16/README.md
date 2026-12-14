# FLUX.1 Lite 8B on A100

[Freepik's FLUX.1 Lite](https://huggingface.co/Freepik/flux.1-lite-8B/tree/16b9373dd3d05bc5f125558f5e2b8470fbb873e8) uses an 8B transformer distilled from FLUX.1-dev. This [BF16 preset](config.json) follows the author's example with 28 steps, guidance 3.5 and a 1024 × 1024 output.

## Inference

Run from the repository root. The first run downloads the Diffusers checkpoint from Hugging Face. A CPU generator supplies the initial noise. Both text encoders, the transformer and the VAE run on one A100.

```sh
bash tianyi/models/flux_lite_8b_bf16/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_lite_8b_bf16/bench.png
```

## GenEval

```sh
python3 evaluation/geneval/evaluate.py --model flux_lite_8b_bf16
```

The [GenEval subset](../../../evaluation/geneval/README.md) pairs 100 prompts with seeds 42–141. The score averages the accuracies for 80 single-object prompts and 20 two-object prompts.
