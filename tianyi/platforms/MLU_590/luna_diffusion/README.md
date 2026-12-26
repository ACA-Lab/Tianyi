# Luna Diffusion on MLU590

Luna Diffusion is a Stable Diffusion fine-tune for stylized fantasy illustrations.
The [A100 configuration](../../../models/luna_diffusion/config.json) loads the [published Diffusers components](https://huggingface.co/proximasanfinetuning/luna-diffusion/tree/b119f82f9979a0c3a8310983c3b8991ecd184fb5) in FP16. The sampler uses DDIM for 50 steps.

## Inference

Run from the repository root. The first run downloads the weights from Hugging Face.
The CPU creates the initial noise from the seed. MLU590 generates a 512 × 512 image with guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/luna_diffusion/run.sh \
    --prompt 'an illustration of a moonlit lake and a stone bridge' --seed 42 --output /outputs/luna_diffusion/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and seeds 42–141.
The CPU detector scores each category separately. A100 and MLU590 both scored
**0.66875** across the single-object and two-object categories.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model luna_diffusion
```

Results are written to `outputs/luna_diffusion/geneval100-mlu590/geneval_metrics.json`.
