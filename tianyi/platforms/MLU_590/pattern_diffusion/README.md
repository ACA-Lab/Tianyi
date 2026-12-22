# Pattern Diffusion on MLU590

[Pattern Diffusion](https://huggingface.co/Arrexel/pattern-diffusion/tree/89dbf0d25ec8621d880bfa07edf8275cb1e176d6) generates seamless surface patterns from text. It is based on Stable Diffusion 2. MLU590 and A100 share the [weights and sampling settings](../../../models/pattern_diffusion/config.json). Both follow the [author's example](https://huggingface.co/Arrexel/pattern-diffusion/blob/89dbf0d25ec8621d880bfa07edf8275cb1e176d6/README.md) with 50 DDPM steps at 1024 × 1024. The pipeline shifts the latents for the first 40 steps and uses circular padding for the last nine steps and VAE decoding.

## Inference

Run from the repository root. The first run downloads the checkpoint from Hugging Face. The model runs in FP16 on one MLU590.

```bash
bash tianyi/platforms/MLU_590/pattern_diffusion/run.sh \
    --prompt 'a repeating pattern of blue flowers and green leaves on white cotton' --seed 42 \
    --output /outputs/pattern_diffusion/sample.png
```

## GenEval

The [GenEval script](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The run scored **0.18750** on MLU590 and **0.19375** on A100. Both scores include all 100 prompts.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model pattern_diffusion
```
