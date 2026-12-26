# Vintage Ads on A100

[Vintage Ads](https://huggingface.co/multimodalart/vintage-ads-flux/tree/ec5e2dbc1ff3b5a60ade6fb7ef3e56c6f3801e0d)
adapts FLUX.1-dev to the style of vintage print advertisements. This [preset](config.json)
adds `a vintage ad of` to the start of each prompt.

## Inference

Build the [A100 image](../../../dockerfiles/README.md) and run from the repository root.
The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. Both platforms use BF16,
20 FlowMatch Euler steps and guidance 3.5 at 512 × 512.

```sh
bash tianyi/models/multimodalart_flux_vintage_ads_trigger/run.sh \
    --prompt 'a red bicycle' --seed 42 --output /outputs/multimodalart_flux_vintage_ads.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141.
The model receives the same trigger for every prompt. Scoring uses the original object labels.

```sh
python3 evaluation/geneval/evaluate.py --model multimodalart_flux_vintage_ads_trigger
```
