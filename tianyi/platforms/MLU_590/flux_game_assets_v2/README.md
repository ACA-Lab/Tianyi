# FLUX Game Assets v2 on MLU590

[FLUX Game Assets v2](https://huggingface.co/gokaygokay/Flux-Game-Assets-LoRA-v2/tree/f7c4404eafa982c94ea4eb584556025b710d9050) is a FLUX.1-dev LoRA for game props. The launcher downloads the adapter from Hugging Face and the [base model](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

## Inference

Both platforms apply the LoRA at inference time without merging it into the base weights. The VAE decodes in FP32. Run from the repository root with the shared MLU590 image.

```bash
bash tianyi/platforms/MLU_590/flux_game_assets_v2/run.sh \
    --prompt 'a bronze key with a red gem, game item' --seed 42 --output /outputs/flux_game_assets_v2/sample.png
```

## GenEval

The evaluator uses the [A100 settings](../../../models/flux_game_assets_v2/config.json) for the first 100 prompts. It generates one 512 × 512 image per prompt with seeds 42–141, 50 FlowMatch Euler steps and guidance 7.5.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model flux_game_assets_v2
```

The [GenEval](../../../../evaluation/geneval/README.md) detector runs on CPU in the same container. The scores were **0.81250** on MLU590 and **0.78750** on A100.
