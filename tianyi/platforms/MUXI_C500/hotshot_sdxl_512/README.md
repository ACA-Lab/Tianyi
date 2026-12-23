# Hotshot SDXL-512 on MetaX C500

Hotshot SDXL-512 is an SDXL fine-tune for generating images near 512 × 512.
This runner follows the [author's example](https://huggingface.co/hotshotco/SDXL-512/tree/f2710b284a1c0a8b28dfffc3797cc82cb6ec09fe)
with 50 Euler ancestral steps, guidance 5 and an empty negative prompt.
The [configuration](config.json) sets the SDXL size conditioning separately
from the 512 × 512 output.

## Inference

Build the [shared C500 image](../README.md#setup) and set
`MUXI_RENDER_DEVICE` to your card's render node. The first run downloads the
FP32 weights from Hugging Face. A CPU generator supplies the initial noise.

```sh
bash tianyi/platforms/MUXI_C500/hotshot_sdxl_512/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/hotshot_sdxl_512/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image per
prompt with seeds 42–141. The CPU detector scores all 100 images.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hotshot_sdxl_512
```
