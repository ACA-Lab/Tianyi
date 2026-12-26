# Canopus UltraRealism 2.0 on MetaX C500

The [Canopus UltraRealism 2.0 LoRA](https://huggingface.co/prithivMLmods/Canopus-LoRA-Flux-UltraRealism-2.0)
adds photographic detail to FLUX.1-dev images. It uses BF16 at 1024 × 1024
with 50 FlowMatch Euler steps, guidance 3.5 and a 512-token limit.

## Inference

Follow the [C500 setup](../README.md#setup). The runner downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/canopus_flux_ultrarealism_2/run.sh \
  --prompt 'a photo of a park bench after the rain' --seed 42 --output /outputs/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts
with CPU seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model canopus_flux_ultrarealism_2
```
