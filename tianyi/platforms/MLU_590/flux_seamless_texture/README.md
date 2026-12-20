# FLUX Seamless Texture on MLU590

[FLUX Seamless Texture](https://huggingface.co/gokaygokay/Flux-Seamless-Texture-LoRA/tree/7ac92febda001f54e39b1434de5984c38dd36c33) is a FLUX.1-dev LoRA for tileable textures. The launcher downloads the adapter from Hugging Face and the [base model](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

## Inference

Both platforms apply the LoRA at inference time without merging it into the base weights. The VAE decodes in FP32. Run from the repository root with the shared MLU590 image.

```bash
bash tianyi/platforms/MLU_590/flux_seamless_texture/run.sh \
    --prompt 'seamless texture of mossy stone tiles' --seed 42 --output /outputs/flux_seamless_texture/sample.png
```

## GenEval

The evaluator uses the [A100 settings](../../../models/flux_seamless_texture/config.json) for the first 100 prompts. It generates one 512 × 512 image per prompt with seeds 42–141, 50 FlowMatch Euler steps and guidance 7.5.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model flux_seamless_texture
```

The [GenEval](../../../../evaluation/geneval/README.md) detector runs on CPU in the same container. The scores were **0.72500** on MLU590 and **0.70625** on A100.
