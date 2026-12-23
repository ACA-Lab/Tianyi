# Ghibli Characters FLUX LoRA on A100

[This LoRA](https://huggingface.co/alvarobartt/ghibli-characters-flux-lora/tree/ed846114c71efc525e7f5a51e274dc976bb970a8)
adapts FLUX.1-dev for illustrated characters. The launcher downloads the adapter from Hugging Face and
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope. The pipeline runs in BF16 with model CPU offload.

## Inference

```bash
bash tianyi/models/ghibli_characters_flux_lora/run.sh \
    --prompt 'a florist arranging sunflowers by a window' --seed 42 --output /outputs/ghibli_characters_flux_lora.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and
seeds 42–141. The sampling settings are 1024 × 768, 30 FlowMatch Euler steps, guidance 3.5 and a 256-token limit.

```bash
python3 evaluation/geneval/evaluate.py --model ghibli_characters_flux_lora
```
