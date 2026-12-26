# FLUX Super Realism on MetaX C500

The [FLUX Super Realism LoRA](https://huggingface.co/strangerzonehf/Flux-Super-Realism-LoRA)
adds photographic detail to FLUX.1-dev images. It uses BF16 at 1024 × 1024
with 28 FlowMatch Euler steps, guidance 6 and a 512-token limit.

## Inference

Follow the [C500 setup](../README.md#setup). The runner downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. The runner adds the `Super Realism,` prefix automatically.

```sh
bash tianyi/platforms/MUXI_C500/strangerzone_flux_super_realism/run.sh \
  --prompt 'a red bicycle leaning against a brick wall' --seed 42 --output /outputs/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts
with CPU seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_super_realism
```
