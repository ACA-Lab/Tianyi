# Cute 3D Kawaii on A100

[Cute 3D Kawaii](https://huggingface.co/strangerzonehf/Flux-Cute-3D-Kawaii-LoRA/tree/a07768e1de75fc2ef819b7230372bb32665087d9)
renders objects as rounded, toy-like 3D characters. This [preset](config.json)
adds `Cute 3d Kawaii` to the start of each prompt.

## Inference

Build the [A100 image](../../../dockerfiles/README.md) and run from the repository root.
The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. Both platforms use BF16,
20 FlowMatch Euler steps and guidance 3.5 at 768 × 1024.

```sh
bash tianyi/models/strangerzone_flux_cute_3d_kawaii_trigger/run.sh \
    --prompt 'a teapot with a smiling face' --seed 42 --output /outputs/strangerzone_flux_cute_3d_kawaii.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141.
The model receives the same trigger for every prompt. Scoring uses the original object labels.

```sh
python3 evaluation/geneval/evaluate.py --model strangerzone_flux_cute_3d_kawaii_trigger
```
