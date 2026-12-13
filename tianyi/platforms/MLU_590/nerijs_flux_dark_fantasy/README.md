# Dark Fantasy Illustration v2 on MLU590

[Dark Fantasy Illustration](https://huggingface.co/nerijs/dark-fantasy-illustration-flux/tree/f683fc8437128a8c09c10d85ebc33e6c119470c8) gives FLUX.1-dev the look of a retro fantasy illustration. The [A100 preset](../../../models/nerijs_flux_dark_fantasy/config.json) uses the author's v2 weights at strength 1.2. Write a natural prompt without a trigger word.

## Inference

Run from the repository root. The launcher downloads FLUX.1-dev from ModelScope and the LoRA from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/nerijs_flux_dark_fantasy/run.sh --prompt 'a castle above a misty valley' --seed 42 --output /outputs/dark_fantasy.png
```

The CPU generates the initial noise. Each model component moves to MLU590 when needed. The pipeline runs 28 steps at 1024 × 1024 with guidance 3.5, using FP16 for denoising and FP32 for VAE decoding.

## GenEval

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model nerijs_flux_dark_fantasy
```

The [GenEval subset](../../../../evaluation/geneval/README.md) uses seeds 42–141. The score averages accuracy on 80 single-object prompts and 20 two-object prompts.
