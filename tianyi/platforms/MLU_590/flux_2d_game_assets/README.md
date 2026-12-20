# FLUX 2D Game Assets on MLU590

[FLUX 2D Game Assets](https://huggingface.co/gokaygokay/Flux-2D-Game-Assets-LoRA/tree/61c3e47e0568abae216f7c16d511473aced59489) is a FLUX.1-dev LoRA for 2D game sprites. The launcher downloads the adapter from Hugging Face and the [base model](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

## Inference

Both platforms apply the LoRA at inference time without merging it into the base weights. The VAE decodes in FP32. Run from the repository root with the shared MLU590 image.

```bash
bash tianyi/platforms/MLU_590/flux_2d_game_assets/run.sh \
    --prompt 'a wooden shield, 2D game sprite' --seed 42 --output /outputs/flux_2d_game_assets/sample.png
```

## GenEval

The evaluator uses the [A100 settings](../../../models/flux_2d_game_assets/config.json) for the first 100 prompts. It generates one 512 × 512 image per prompt with seeds 42–141, 50 FlowMatch Euler steps and guidance 7.5.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model flux_2d_game_assets
```

The [GenEval](../../../../evaluation/geneval/README.md) detector runs on CPU in the same container. The scores were **0.60625** on MLU590 and **0.58125** on A100.
