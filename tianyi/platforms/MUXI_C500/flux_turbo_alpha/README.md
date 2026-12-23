# FLUX.1 Turbo Alpha on MetaX C500

The [FLUX.1 Turbo Alpha LoRA](https://huggingface.co/alimama-creative/FLUX.1-Turbo-Alpha)
accelerates FLUX.1-dev by distilling image generation into eight steps. The runner fuses the LoRA at strength 1.0 and uses
BF16 at 1024 × 1024, guidance 3.5 and a 512-token limit.

## Inference

Follow the [C500 setup](../README.md#setup). The runner downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/flux_turbo_alpha/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts
with CPU seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_turbo_alpha
```
