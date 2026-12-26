# LogoRedmond on MLU590

LogoRedmond is a LoRA for generating logos with SDXL Base 1.0. The adapter
runs at its default scale. On MLU590 the UNet adds each convolution bias
after rounding the result to FP16.

## Inference

Run from the repository root. The first run downloads
[LogoRedmond](https://huggingface.co/artificialguybr/LogoRedmond-LogoLoraForSDXL/tree/7d0361f0d4cd5d23bbfca3e835e195cd343e25ee)
from Hugging Face and [SDXL Base](../../../models/lora_bases.json) from ModelScope.
The [A100 configuration](../../../models/logo_redmond/config.json) uses a CPU
generator, 50 Euler steps, 512 × 512 resolution and guidance 7.5. Omitting the
negative prompt lets SDXL use zero embeddings for the unconditional branch.

```bash
bash tianyi/platforms/MLU_590/logo_redmond/run.sh \
    --prompt 'a mountain logo' --seed 42 --output /outputs/logo_redmond/mountain.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model logo_redmond
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141.
The CPU evaluator averages the accuracies for 80 single-object and 20 two-object
prompts. MLU590 scored **0.34375** and A100 scored **0.3375**.
