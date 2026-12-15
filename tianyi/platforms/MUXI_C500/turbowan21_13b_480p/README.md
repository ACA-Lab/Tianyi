# TurboWan 2.1 1.3B 480p on MetaX C500

[TurboWan 2.1 1.3B](https://huggingface.co/TurboDiffusion/TurboWan2.1-T2V-1.3B-480P/tree/604763ecc3021988497f38c421fc9fc9a1bac1a8)
generates a video from a text prompt in four steps. The [A100 settings](../../../models/turbowan21_13b_480p/config.json)
use sparse linear attention with a top-k ratio of 0.1.
The 1.3B checkpoint uses standard normalization and BF16 projections.
C500 processes each 128-row query block as two 64-row tiles with the
same sparse attention indices.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run
downloads the transformer and the [Wan VAE, UMT5 encoder and tokenizer](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B).

```sh
tianyi/platforms/MUXI_C500/turbowan21_13b_480p/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/turbowan21_13b_480p.mp4
```

[VBench](../../../../evaluation/vbench_t2v/README.md) evaluates 33-frame
clips at 832 × 480 and 16 fps for 15 prompts with seeds 42–56. The CPU
evaluator averaged 0.689851 on C500 and 0.687967 on A100 across 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model turbowan21_13b_480p
```
