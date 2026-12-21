# Z-Image-Turbo Training Adapter v2 on MetaX C500

[Ostris's training adapter](https://huggingface.co/ostris/zimage_turbo_training_adapter)
lets a training pipeline use Z-Image-Turbo with a longer sampling schedule.
This example checks generation with the v2 adapter enabled at strength 1.
GenEval measures image content and does not test training stability.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference)
and [select a C500](../README.md#setup).
The first run downloads [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)
and the adapter from Hugging Face. The pipeline uses BF16 weights with
CPU offload. It generates a 512 × 512 image in 24 steps with guidance 2.5.

```sh
bash tianyi/platforms/MUXI_C500/z_image_turbo_training_adapter/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts and CPU seeds 42–141. The evaluator scores one image per prompt
on the selected card.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_turbo_training_adapter
```
