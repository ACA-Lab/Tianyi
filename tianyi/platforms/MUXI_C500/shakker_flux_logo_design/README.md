# Shakker FLUX Logo Design on MetaX C500

[Logo Design](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Logo-Design)
is a FLUX.1-dev LoRA for minimalist logos. The runner adds
`wablogo, logo, Minimalist, ` to each prompt and fuses the adapter at
strength 0.8. It generates 1024 × 1024 images in BF16 with 24 FlowMatch
Euler steps and guidance 3.5.

## Inference

Follow the [C500 setup](../README.md#setup). The launcher downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/shakker_flux_logo_design/run.sh \
  --prompt 'a blue heron on white' --seed 42 --output /outputs/heron.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#shakker-logo-design-on-c500)
uses the first 100 prompts with CPU seeds 42–141. The detector checks
the objects in each original prompt and reports the mean of the two
category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_logo_design
```
