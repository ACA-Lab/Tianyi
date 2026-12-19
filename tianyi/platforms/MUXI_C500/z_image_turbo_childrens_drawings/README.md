# Z-Image-Turbo Children’s Drawings on MetaX C500

This LoRA gives Z-Image-Turbo the look of a child’s drawing. The C500 runner
uses the [A100 configuration](../../../models/z_image_turbo_childrens_drawings/config.json)
and loads the adapter at scale 1. It generates 512 × 512 images in BF16 with
eight steps, guidance 0 and a CPU generator. The C500 adapter computes
attention in FP32 and rounds the result back to BF16. The first patch
projection uses the shared CPU matrix kernel.

## Inference

Use the shared [C500 image](../whitebox_cartoonizer/README.md) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The runner downloads
[Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6)
and the [Children’s Drawings LoRA](https://huggingface.co/ostris/z_image_turbo_childrens_drawings/tree/7fcd66a99149c58741990fca28562a4a581af7a9)
from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/z_image_turbo_childrens_drawings/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100
original prompts with seeds 42–141. The overall score averages the
single-object and two-object accuracy rates.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_turbo_childrens_drawings
```
