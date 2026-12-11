# FLUX Coloring Book LoRA on MetaX C500

This FLUX.1-dev LoRA draws line art for coloring books. The shared A100
inference code runs in BF16 with CPU offload, 512 × 512 images, 20 steps,
guidance 3.5 and a sequence limit of 256. The first run downloads the
[LoRA](https://huggingface.co/renderartist/coloringbookflux/tree/88f377e5c690ebd28391b1253b25f5268fa939dd)
and [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

```bash
tianyi/platforms/MUXI_C500/renderartist_flux_coloring_book/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

[GenEval](../../../../evaluation/geneval/README.md) uses the same 100 prompts
and seeds 42–141 as A100. The CPU scorer measures single-object and two-object
composition. Both platforms scored 0.89375 on this subset.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model renderartist_flux_coloring_book
```
