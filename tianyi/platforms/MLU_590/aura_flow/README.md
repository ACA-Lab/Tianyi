# AuraFlow on MLU590

AuraFlow is a text-to-image model that uses a UMT5 text encoder and a flow
transformer. Both run in FP16, and the VAE decodes in FP32. The A100 example
splits the components across two cards. This version fits on one MLU590 and
follows the A100 rounding order in the UMT5 gate projections and attention blocks.

## Inference

Run from the repository root. The first run downloads the
[original AuraFlow checkpoint](https://huggingface.co/fal/AuraFlow/tree/f16d500f22e8689f10581936c6a453d7c6fe646a).
The [shared settings](../../../models/aura_flow/config.json) use 50 FlowMatch
Euler steps at 512 × 512, shift 1.73, guidance 7.5, an empty negative prompt
and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/aura_flow/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/aura_flow/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model aura_flow
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds
42–141. The CPU evaluator counted 77/80 single-object and 14/20 two-object
prompts as correct. Mean accuracy was **0.83125** on MLU590 and **0.80625** on A100.
