# Shakker AWPortrait-FL on MLU590

AWPortrait-FL is a FLUX model for portrait photography. Both text encoders and
the denoiser run in FP16. On MLU590 the T5 encoder uses Transformers’ RMSNorm
to preserve the FP16 rounding step. The shared VAE decoder converts its input
to FP32 before decoding.

## Inference

Run from the repository root. The first run downloads the
[full checkpoint](https://huggingface.co/Shakker-Labs/AWPortrait-FL/tree/4a561ed1f5be431d8080913ec7f3e0e989da3bcd).
The [shared configuration](../../../models/shakker_awportrait_fl/config.json)
uses 28 steps at 1024 × 1024, guidance 3.5, a 512-token T5 limit and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/shakker_awportrait_fl/run.sh \
    --prompt 'a portrait in soft window light' --seed 42 --output /outputs/shakker_awportrait_fl/portrait.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model shakker_awportrait_fl
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds
42–141. The CPU evaluator counted 78/80 single-object and 18/20 two-object
prompts as correct. Mean accuracy was **0.93750** on MLU590 and **0.90625** on A100.
