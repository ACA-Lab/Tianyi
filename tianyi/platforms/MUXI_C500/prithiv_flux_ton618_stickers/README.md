# Ton618 Only Stickers on MetaX C500

The [Ton618 Only Stickers LoRA](https://huggingface.co/prithivMLmods/Ton618-Only-Stickers-Flux-LoRA)
turns text descriptions into sticker illustrations. It runs on FLUX.1-dev in BF16 at 1024 × 1024
with 28 FlowMatch Euler steps, guidance 3.5 and a 512-token limit.

## Inference

Follow the [C500 setup](../README.md#setup). The runner downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. It adds the `Only Sticker,`
prefix automatically.

```sh
bash tianyi/platforms/MUXI_C500/prithiv_flux_ton618_stickers/run.sh \
  --prompt 'a cat wearing a space helmet' --seed 42 --output /outputs/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts
with the same prefix and CPU seeds 42–141. The score averages single-object
and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model prithiv_flux_ton618_stickers
```
