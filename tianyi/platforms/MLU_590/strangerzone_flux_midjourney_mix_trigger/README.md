# Midjourney Mix on MLU590

[Midjourney Mix](https://huggingface.co/strangerzonehf/Flux-Midjourney-Mix-LoRA/tree/7403da5790dc799ac5343faf74b26d25dafc4c88)
adds a cinematic illustration style to FLUX.1-dev. This [preset](../../../models/strangerzone_flux_midjourney_mix_trigger/config.json)
adds `midjourney mix` to the start of each prompt.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and run from the repository root.
The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. Both platforms use BF16,
20 FlowMatch Euler steps and guidance 3.5 at 768 × 1024.

```sh
bash tianyi/platforms/MLU_590/strangerzone_flux_midjourney_mix_trigger/run.sh \
    --prompt 'a blue train crossing a gorge' --seed 42 --output /outputs/strangerzone_flux_midjourney_mix.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141.
The model receives the same trigger for every prompt. Scoring uses the original object labels.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model strangerzone_flux_midjourney_mix_trigger
```
