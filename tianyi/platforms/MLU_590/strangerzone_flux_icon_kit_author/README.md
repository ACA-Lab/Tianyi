# FLUX Icon Kit LoRA on MLU590

[Icon Kit](https://huggingface.co/strangerzonehf/Flux-Icon-Kit-LoRA/tree/79b299516171e85ffa4c860729e771287e0e7c57)
turns everyday objects into compact illustrations for app icons. Start the prompt with
`Icon Kit` to use the style. The launcher downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images)
and run from the repository root.

The [author preset](../../../models/strangerzone_flux_icon_kit_author/config.json) uses BF16, 1280 × 832 pixels, 30 FlowMatch Euler
steps and guidance 3.5. The text encoders, transformer and VAE run on the
MLU590 in turn.

```sh
bash tianyi/platforms/MLU_590/strangerzone_flux_icon_kit_author/run.sh \
    --prompt 'Icon Kit, a red sailboat on a blue background' --seed 42 --output /outputs/icon.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) uses the first 100 prompts unchanged and CPU seeds 42–141.
The score averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model strangerzone_flux_icon_kit_author
```
