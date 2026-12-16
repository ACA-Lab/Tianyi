# TurboWan 2.1 14B 720p on MetaX C500

[TurboWan 2.1](https://huggingface.co/TurboDiffusion/TurboWan2.1-T2V-14B-720P)
turns a text prompt into an 81-frame video at 1280 × 720 and 16 fps.
The [A100 sampler](../../../models/turbowan21_14b_720p/config.json) uses
four steps, sigma max 80 and sparse linear attention with a top-k ratio of 0.1.
C500 uses INT8 projections and splits each 128-row query block into two
tiles that share the same attention indices.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to the allocated card. The launcher downloads the
quantized transformer and the [Wan VAE, UMT5 encoder and tokenizer](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B)
from Hugging Face.

```sh
tianyi/platforms/MUXI_C500/turbowan21_14b_720p/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates 15 clips
with seeds 42–56 and averages the 16 dimension scores on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model turbowan21_14b_720p
```
