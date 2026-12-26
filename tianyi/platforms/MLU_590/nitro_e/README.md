# Nitro-E on MLU590

Nitro-E is AMD's distilled E-MMDiT text-to-image model. This entry uses
the 512 × 512 BF16 checkpoint, four FlowMatch Euler steps, and zero guidance.
It derives the initial noise from the seed with the same Philox subsequences
used by the A100 run. The CPU Box–Muller calculation can round individual
noise values differently. The checkpoint comes from Hugging Face. The text
encoder and VAE use the pinned ModelScope files.
[Checkpoint](https://huggingface.co/amd/Nitro-E/tree/3ad0c9fd2087ac6f99f26db5318837aa1c7fe385)

## Inference

```sh
bash tianyi/platforms/MLU_590/nitro_e/run.sh --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model nitro_e
```

Evaluation runs the first 100 GenEval prompts with seeds 42–141 and reports
the mean of the single-object and two-object category scores.
[GenEval evaluation](../../../../evaluation/geneval/README.md)
