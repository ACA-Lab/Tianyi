# FLUX CineStill on MetaX C500

FLUX CineStill generates photographs with a film look using a LoRA on FLUX.1-dev. The C500 runner uses the same BF16 pipeline as A100 with 512 × 512 output, 20 denoising steps, guidance 3.5, and a CUDA seed. The first run downloads the pinned base and adapter. [Base weights](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560) · [CineStill adapter](https://huggingface.co/adirik/flux-cinestill/tree/8019f0437cd7e5072d04bd6420200153c7f16394)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/flux_cinestill/run.sh \
  --prompt "A photo of a bench at night" --seed 42 --output /outputs/cinestill.png
```

## Evaluation

The archived C500 and A100 GenEval runs each scored **0.94375** on the same 100 prompts. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_cinestill
```
