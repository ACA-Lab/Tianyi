# Stable Diffusion 3.5 Small Preview 1 on MLU590

This text-to-image checkpoint uses the
[author’s SD3 Small pipeline](https://github.com/kpsss34/ComfyUI-kpsss34/blob/3ad8381df077dfe24faaac8505a53a26dc34ee65/pipeline_stable_diffusion_3_S.py).
The shared MLU590 image includes that pipeline. On MLU590, Transformers’ T5
normalization keeps the input to the next projection in FP16.

## Inference

Run from the repository root. The first run downloads the
[checkpoint](https://huggingface.co/kpsss34/Stable-Diffusion-3.5-Small-Preview1/tree/27e29cb6049adaf0fd84f49a2a62b4df425f2f40).
The [shared configuration](../../../models/sd35_small_preview1/config.json)
uses 28 steps at 1024 × 1024, guidance 4.5, an empty negative prompt and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/sd35_small_preview1/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/sd35_small_preview1/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model sd35_small_preview1
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds
42–141. Both platforms scored **0.89375**. The CPU evaluator counted 79/80
single-object and 16/20 two-object prompts as correct on MLU590.
