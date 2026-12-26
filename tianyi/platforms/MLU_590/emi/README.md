# Emi on MLU590

[Emi](https://huggingface.co/aipicasso/emi) is an SDXL illustration model by AI Picasso.
The [pipeline](../../../models/emi/config.json) follows the author's Euler ancestral example with
20 steps, guidance 5, 1024 × 1024 output and no negative prompt. A CPU generator
supplies the noise for each seed.

## Inference

Request access on Hugging Face and set `HF_TOKEN` before the first run.
Run from the repository root to download the pinned weights and write a PNG.

```sh
bash tianyi/platforms/MLU_590/emi/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/emi/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model emi
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141.
The score averages accuracy on 80 single-object and 20 two-object prompts.
