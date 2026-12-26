# Super Realism on A100

[Super Realism](https://huggingface.co/strangerzonehf/Flux-Super-Realism-LoRA/tree/321693353a5c05fe013ad431578d97e866159515)
is a FLUX.1-dev LoRA for realistic photography. This [preset](config.json)
adds `Super Realism` to the start of each prompt.

## Inference

Build the [A100 image](../../../dockerfiles/README.md) and run from the repository root.
The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. Both platforms use BF16,
28 FlowMatch Euler steps and guidance 6 at 1024 × 1024.

```sh
bash tianyi/models/strangerzone_flux_super_realism_trigger/run.sh \
    --prompt 'a red bicycle leaning against a brick wall' --seed 42 --output /outputs/strangerzone_flux_super_realism.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141.
The model receives the same trigger for every prompt. Scoring uses the original object labels.

```sh
python3 evaluation/geneval/evaluate.py --model strangerzone_flux_super_realism_trigger
```
