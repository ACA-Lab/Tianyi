# FLUX 2D Game Assets on A100

[2D Game Assets](https://huggingface.co/gokaygokay/Flux-2D-Game-Assets-LoRA/tree/61c3e47e0568abae216f7c16d511473aced59489)
is a FLUX.1-dev LoRA for illustrated game items. The launcher downloads the
[base model](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and loads the adapter from Hugging Face without merging it.

## Inference

Run from the repository root with the [A100 image](../../../dockerfiles/README.md).
The model generates 512 × 512 images in 50 FlowMatch Euler steps with
guidance 7.5. The VAE decodes in FP32.

```bash
bash tianyi/models/flux_2d_game_assets/run.sh \
    --prompt 'a painted wooden treasure chest with brass fittings' --seed 42 \
    --output /outputs/flux_2d_game_assets/chest.png
```

## Evaluation

Use `--full` to score all 553 [GenEval](../../../evaluation/geneval/README.md)
prompts across six categories. The CPU generator uses seeds 42–594.

```bash
python3 evaluation/geneval/evaluate.py --model flux_2d_game_assets --full
```
