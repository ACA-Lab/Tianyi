# Ekmix Diffusion on MLU590

[Ekmix Diffusion](https://huggingface.co/EK12317/Ekmix-Diffusion/tree/5ea7742a08855c4a86f89167505b96e36b69ae99) generates images from text using Stable Diffusion. The Hugging Face release omits the tokenizer, so both platforms load the same pinned SD 1.5 tokenizer from ModelScope.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/ekmix_diffusion/config.json) use DDIM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/ekmix_diffusion/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/ekmix_diffusion/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.72500** on MLU590 and **0.72500** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model ekmix_diffusion
```
