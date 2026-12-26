# FLUX How2Draw on MLU590

[FLUX How2Draw](https://huggingface.co/glif/how2draw/tree/485c751ecf99e3f04e69b58d363f2c3bb9a76fa4) is a FLUX.1-dev LoRA for step-by-step drawing guides. The launcher downloads the adapter from Hugging Face and the [base model](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

## Inference

Both platforms apply the LoRA at inference time without merging it into the base weights. The VAE decodes in FP32. Run from the repository root with the shared MLU590 image.

```bash
bash tianyi/platforms/MLU_590/glif_how2draw/run.sh \
    --prompt 'a step-by-step drawing of a cat' --seed 42 --output /outputs/glif_how2draw/sample.png
```

## GenEval

The evaluator uses the [A100 settings](../../../models/glif_how2draw/config.json) for the first 100 prompts. It generates one 1024 × 1024 image per prompt with seeds 42–141, 28 FlowMatch Euler steps and guidance 3.5.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model glif_how2draw
```

The [GenEval](../../../../evaluation/geneval/README.md) detector runs on CPU in the same container. The scores were **0.98750** on MLU590 and **0.96250** on A100.
