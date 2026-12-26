# FLUX Game Assets v2 LoRA on Ascend 910B

Use [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) with the [LoRA from Hugging Face](https://huggingface.co/gokaygokay/Flux-Game-Assets-LoRA-v2) and [A100 settings](../../../models/flux_game_assets_v2/config.json).

```bash
bash tianyi/platforms/Ascend_910B/flux_game_assets_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_game_assets_v2/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model flux_game_assets_v2
```
