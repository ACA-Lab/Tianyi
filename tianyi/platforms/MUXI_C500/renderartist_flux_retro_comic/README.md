# Retro Comic Flux v2 on MetaX C500

[Retro Comic Flux v2](https://huggingface.co/renderartist/retrocomicflux/tree/46f73222df6c97c9f56c3bef42a11979ba5d5aeb)
renders colorful retro comic panels. The runner downloads the LoRA from Hugging Face
and [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560)
from ModelScope.

## Inference

Build the [shared image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to the allocated card's render node. Run from the repository root.
The BF16 pipeline uses model CPU offload, 20 DEIS steps and LoRA strength 0.8.
It produces one 512 × 512 image at guidance 3.5.

```bash
bash tianyi/platforms/MUXI_C500/renderartist_flux_retro_comic/run.sh \
  --prompt 'c0m1c, comic book panel of a red train crossing a valley' \
  --seed 42 --output /outputs/renderartist_flux_retro_comic/example.png
```

## Evaluation

Run [GenEval](../../../../evaluation/geneval/README.md) on all 553 prompts with
device seeds 42–594. Omit `--full` to run the first 100.
The matched A100 run uses the same DEIS scheduler and LoRA strength of 0.8.
The default A100 launcher uses FlowMatch Euler and strength 1.0.
The example above includes the author's style words. GenEval uses the original prompts.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model renderartist_flux_retro_comic --full
```
