# Shakker FLUX Logo Design

[Logo Design](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Logo-Design/tree/3c09a22c71712dabcaaa8decadf73283419c4705) is a FLUX.1-dev LoRA that generates minimalist logos from short descriptions. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the adapter from Hugging Face.

## Inference

Run from the repository root. The launcher fuses the adapter at scale 0.8 and prepends `wablogo, logo, Minimalist,` to each prompt.

```sh
bash tianyi/models/shakker_flux_logo_design/run.sh \
    --prompt 'a lemon with a leaf shaped like a sail' --seed 42 --output /outputs/logo_design.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141. Both platforms use the [same settings](config.json) for BF16 inference at 1024 × 1024 with 24 FlowMatch Euler steps and guidance 3.5.

```sh
python3 evaluation/geneval/evaluate.py --model shakker_flux_logo_design
```
