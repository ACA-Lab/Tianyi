# PixArt-LCM-XL/2 1024 MS on MetaX C500

[PixArt-LCM](https://huggingface.co/PixArt-alpha/PixArt-LCM-XL-2-1024-MS)
generates 1024 × 1024 images from text in four steps. It uses the
[A100 scheduler and sampling settings](../../../models/pixart_lcm_xl_2_1024_ms/config.json)
with FP16 weights, guidance 0 and a seeded CPU generator. Beautiful Soup
and ftfy clean the text before T5 tokenization.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to the assigned card. The first run downloads the model
from Hugging Face.

```sh
tianyi/platforms/MUXI_C500/pixart_lcm_xl_2_1024_ms/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

At the first timestep, C500 splits the first self-attention layer’s query,
key and value projections into two 576-channel products. It rounds the first
partial sum to FP16 to reproduce the A100 accumulation order.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts
with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixart_lcm_xl_2_1024_ms
```
