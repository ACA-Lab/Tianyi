# FLUX Icon Kit on MetaX C500

The [FLUX Icon Kit LoRA](https://huggingface.co/strangerzonehf/Flux-Icon-Kit-LoRA)
generates sets of icons with FLUX.1-dev. It uses BF16 at 1280 × 832
with 30 FlowMatch Euler steps, guidance 3.5 and a 512-token limit.

## Inference

Follow the [C500 setup](../README.md#setup). The runner downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/strangerzone_flux_icon_kit/run.sh \
  --prompt 'a set of weather icons on a white background' --seed 42 --output /outputs/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts
with CPU seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_icon_kit
```
