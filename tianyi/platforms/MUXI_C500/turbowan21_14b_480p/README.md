# TurboWan 2.1 14B 480p on MetaX C500

[TurboWan 2.1 14B](https://huggingface.co/TurboDiffusion/TurboWan2.1-T2V-14B-480P/tree/2efcbc4fcfa180404a03d1ea654dccf09bdb3560)
generates a video from a text prompt in four steps. The [A100 settings](../../../models/turbowan21_14b_480p/config.json)
use sparse linear attention with a top-k ratio of 0.1.
The quantized transformer uses INT8 projections and FastNorm. The C500
kernel processes each 128-row query block as four 32-row tiles with the
same sparse attention indices.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run
downloads the transformer and the [Wan VAE, UMT5 encoder and tokenizer](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B).

```sh
tianyi/platforms/MUXI_C500/turbowan21_14b_480p/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/turbowan21_14b_480p.mp4
```

[VBench](../../../../evaluation/vbench_t2v/README.md) evaluates 81-frame
clips at 832 × 480 and 16 fps for 15 prompts with seeds 42–56. The CPU
evaluator averaged 0.690247 on C500 and 0.682152 on A100 across 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model turbowan21_14b_480p
```
