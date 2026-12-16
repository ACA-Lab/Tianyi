# Ghibli Characters FLUX LoRA on MLU590

This LoRA adapts FLUX.1-dev for illustrated characters. It runs at the default
scale of 1.0 on the BF16 base model. Diffusers offloads idle components to host
memory so inference fits on one MLU590.

## Inference

Run from the repository root. The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the [LoRA](https://huggingface.co/alvarobartt/ghibli-characters-flux-lora/tree/ed846114c71efc525e7f5a51e274dc976bb970a8)
from Hugging Face. The [A100 configuration](../../../models/ghibli_characters_flux_lora/config.json)
sets 512 × 512, 20 Euler steps, guidance 3.5 and a 256-token limit.
The MLU adapter uses Philox to approximate the initial CUDA noise.

```bash
bash tianyi/platforms/MLU_590/ghibli_characters_flux_lora/run.sh \
    --prompt 'a florist arranging sunflowers by a window' --seed 42 --output /outputs/ghibli_characters_flux_lora/florist.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model ghibli_characters_flux_lora
```

[GenEval](../../../../evaluation/geneval/README.md) uses 80 single-object and
20 two-object prompts with seeds 42–141. The CPU scorer gave both platforms
a mean accuracy of **0.83125**. The verdicts matched on 96 of the 100 prompts.
