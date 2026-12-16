# Hotshot SDXL-512 on MetaX C500

Hotshot SDXL-512 is an SDXL fine-tune for generating images near 512 × 512.
This runner follows the [author's example](https://huggingface.co/hotshotco/SDXL-512/tree/f2710b284a1c0a8b28dfffc3797cc82cb6ec09fe)
with Euler Ancestral, 50 steps and an empty negative prompt. The paired A100 and C500 runs
use the pipeline default guidance of 5.0. The [original A100 configuration](../../../models/hotshot_sdxl_512/config.json)
sets guidance to 7.5.
SDXL receives 4096 × 4096 as the original size and 1024 × 1024 as the target
size for conditioning. The output is 512 × 512.

## Inference

Set `MUXI_RENDER_DEVICE` for the [shared C500 image](../whitebox_cartoonizer/README.md#inference).
The runner downloads the FP16 model from Hugging Face and draws noise on CPU.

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
