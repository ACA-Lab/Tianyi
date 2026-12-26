# Cute 3D Kawaii on MLU590

[Cute 3D Kawaii](https://huggingface.co/strangerzonehf/Flux-Cute-3D-Kawaii-LoRA/tree/a07768e1de75fc2ef819b7230372bb32665087d9)
renders objects as rounded, toy-like 3D characters. This [preset](../../../models/strangerzone_flux_cute_3d_kawaii_trigger/config.json)
adds `Cute 3d Kawaii` to the start of each prompt.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and run from the repository root.
The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. Both platforms use BF16,
20 FlowMatch Euler steps and guidance 3.5 at 768 × 1024. The MLU scales
queries and keys before each BF16 dot product and processes 512 queries at a time.

```sh
bash tianyi/platforms/MLU_590/strangerzone_flux_cute_3d_kawaii_trigger/run.sh \
    --prompt 'a teapot with a smiling face' --seed 42 --output /outputs/strangerzone_flux_cute_3d_kawaii.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141.
The model receives the same trigger for every prompt. Scoring uses the original object labels.
The detector allows TF32 for convolutions only, matching the A100 scorer.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model strangerzone_flux_cute_3d_kawaii_trigger
```
