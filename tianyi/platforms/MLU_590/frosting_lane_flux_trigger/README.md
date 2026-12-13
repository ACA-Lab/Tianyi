# Frosting Lane on MLU590

[Frosting Lane](https://huggingface.co/alvdansen/frosting_lane_flux/tree/46f22b984e7f492304006d9e75fbf570a2e29320)
gives illustrations the texture of a picture book. This [preset](../../../models/frosting_lane_flux_trigger/config.json)
adds `frstingln illustration` to the start of each prompt.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and run from the repository root.
The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. Both platforms use BF16,
20 FlowMatch Euler steps and guidance 3.5 at 512 × 512.

```sh
bash tianyi/platforms/MLU_590/frosting_lane_flux_trigger/run.sh \
    --prompt 'a small town bakery in winter' --seed 42 --output /outputs/frosting_lane_flux.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141.
The model receives the same trigger for every prompt. Scoring uses the original object labels.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model frosting_lane_flux_trigger
```
