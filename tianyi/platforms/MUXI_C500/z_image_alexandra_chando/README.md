# Z-Image Alexandra Chando LoRA on MetaX C500

The [Z-Image LoRA collection](https://huggingface.co/nphSi/Z-Image-Lora/tree/f452fa0701d02571d7fb1edbcd7654a4e0244676)
includes several adapters. This benchmark uses the Alexandra Chando
adapter with the [Z-Image-Turbo base model](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6).

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run
downloads the base model and LoRA from Hugging Face. Both platforms
use [the same settings](../../../models/z_image_alexandra_chando/config.json)
for BF16 inference with model CPU offload, LoRA scale 1, 512 × 512
images, nine steps and guidance 0.

```sh
bash tianyi/platforms/MUXI_C500/z_image_alexandra_chando/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Generate and score one image for each of the first 100
[GenEval prompts](../../../../evaluation/geneval/README.md).
Both platforms use a CPU generator with seeds 42–141 and keep the
prompts unchanged. GenEval measures object counts on this subset.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_alexandra_chando
```
