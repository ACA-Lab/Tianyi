# Flux Koda on MLU590

[Flux Koda](https://huggingface.co/alvdansen/flux-koda/tree/9812c8d2cf02d836dd851857d7423596fe6558e5) is a FLUX.1-dev LoRA that gives images the warm colors of analog film. The [A100 configuration](../../../models/flux_koda/config.json) uses 20 steps at guidance 3.5, a 256-token T5 limit and 512 × 512 output.

## Inference

The first run downloads the base model from ModelScope and the LoRA from Hugging Face. The MLU runs each component in BF16 and keeps inactive components in host memory. Both platforms use their native random generator with the same seed.

```sh
bash tianyi/platforms/MLU_590/flux_koda/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts on the CPU. With seeds 42–141, the mean over the two categories was **0.775** on MLU590 and **0.8125** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_koda
```
