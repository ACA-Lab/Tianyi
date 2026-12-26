# Creative Template for FLUX on MLU590

This LoRA arranges four photographs around a central cartoon. Describe
the subject only. The launcher appends the layout instructions and merges
the adapter at strength 1.0 on the MLU.

## Inference

From the repository root, use the [MLU590 image](../../../../dockerfiles/README.md).
The first run fetches [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the [LoRA](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-One-Click-Creative-Template/tree/afbc18d632453e452a6baf0a0cc7bbd8a2d7e155)
from Hugging Face. Inference uses BF16 at 960 × 1280 with 24 FlowMatch Euler steps
and guidance 3.5.

```bash
bash tianyi/platforms/MLU_590/shakker_flux_creative_template/run.sh \
    --prompt 'a red bicycle outside a bakery' --seed 42 --output /outputs/shakker_flux_creative_template.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts.
Both platforms draw initial noise on the CPU with seeds 42–141.
The detector allows TF32 for convolutions only, matching the A100 scorer.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model shakker_flux_creative_template
```
