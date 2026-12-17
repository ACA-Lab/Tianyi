# Boris Yeltsin LoRA on MetaX C500

[OpenFree's Boris Yeltsin LoRA](https://huggingface.co/openfree/boris-yeltsin)
adds a portrait subject to [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev).
The runner downloads the adapter from Hugging Face and the base model
from ModelScope. It uses BF16 with CPU offload.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the assigned card.

```sh
bash tianyi/platforms/MUXI_C500/openfree_flux_boris_yeltsin/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and device seeds 42–141. The C500 runner reads the A100 configuration
for 512 × 512 images, 20 steps, guidance 3.5 and a 256-token limit.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_boris_yeltsin
```
