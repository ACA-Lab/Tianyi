# Ghibli Characters FLUX LoRA on MLU590

[This LoRA](https://huggingface.co/alvarobartt/ghibli-characters-flux-lora/tree/ed846114c71efc525e7f5a51e274dc976bb970a8)
adapts FLUX.1-dev for illustrated characters. The launcher downloads the adapter from Hugging Face and
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.
The model runs in BF16 on one MLU590. Idle components stay in host memory.

## Inference

The [A100 preset](../../../models/ghibli_characters_flux_lora/config.json) uses 1024 × 768, 30 FlowMatch Euler steps, guidance 3.5 and a 256-token limit.
The MLU splits attention into blocks of 512 queries. Each block attends to all image and text tokens.

To match the initial noise, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host.

```bash
bash tianyi/platforms/MLU_590/ghibli_characters_flux_lora/run.sh \
    --prompt 'a florist arranging sunflowers by a window' --seed 42 --output /outputs/ghibli_characters_flux_lora.png
```

## GenEval

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and seeds 42–141.
The CPU scorer averages the accuracies for 80 single-object and 20 two-object prompts.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model ghibli_characters_flux_lora
```
