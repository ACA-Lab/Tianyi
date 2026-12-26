# FLUX Vintage Ads LoRA on MetaX C500

[Vintage Ads](https://huggingface.co/multimodalart/vintage-ads-flux) gives
FLUX.1-dev the look of print advertisements. The launcher adds `a vintage ad of`
to the start of the prompt. It generates a 512 × 512 image in BF16 using
20 steps, guidance 3.5 and a 256-token limit.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/multimodalart_flux_vintage_ads/run.sh   --prompt 'a bright red bicycle outside a seaside cafe' --seed 42 --output /outputs/bicycle.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and CPU seeds 42–141. The CPU detector scores each image against the original
prompt.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model multimodalart_flux_vintage_ads
```
