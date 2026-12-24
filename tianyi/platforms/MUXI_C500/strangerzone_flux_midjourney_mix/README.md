# Midjourney Mix on MetaX C500

The [Midjourney Mix LoRA](https://huggingface.co/strangerzonehf/Flux-Midjourney-Mix-LoRA)
generates stylized illustrations from text prompts. It uses BF16 at 768 × 1024
with 20 FlowMatch Euler steps, guidance 3.5 and a 512-token limit.

## Inference

Follow the [C500 setup](../README.md#setup). The runner downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. The runner adds the `midjourney mix,` prefix automatically.

```sh
bash tianyi/platforms/MUXI_C500/strangerzone_flux_midjourney_mix/run.sh \
  --prompt 'a glass observatory above a valley of clouds' --seed 42 --output /outputs/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts
with CPU seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_midjourney_mix
```
