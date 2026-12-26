# Technically Color for Z-Image-Turbo on MetaX C500

[Technically Color](https://huggingface.co/renderartist/Technically-Color-Z-Image-Turbo)
is a style LoRA for [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo).
The runner loads the 2,000-step adapter at strength 1. Its checkpoint omits
alpha, so the loader uses the rank of each down projection as on A100.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference)
and [select a C500](../README.md#setup).
The first run downloads the model and adapter from Hugging Face.
The pipeline uses BF16 weights with CPU offload and generates a
512 × 512 image in eight steps with guidance 0.

```sh
bash tianyi/platforms/MUXI_C500/z_image_turbo_technically_color/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts and CPU seeds 42–141. The evaluator scores one image per prompt
on the selected card.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_turbo_technically_color
```
