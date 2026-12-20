# Mochi 1 Preview on MetaX C500

Mochi 1 Preview generates video from a text prompt. The sampler runs 64
steps with guidance 4.5. An 84-frame request decodes to 79 frames at
848 × 480 and 30 fps. Both platforms use FP32 weights, BF16 autocast,
sequential CPU offload and tiled VAE decoding.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads the
21 files in the [A100 configuration](../../../models/mochi_1_preview/config.json)
from the [Mochi 1 Preview mirror](https://huggingface.co/Xhdyecwig/mochi-1-preview/tree/969ac465e6fc593b3f0dd8f4b66ef58a0d49a32a).

~~~sh
tianyi/platforms/MUXI_C500/mochi_1_preview/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
~~~

## Evaluation

The [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) generates clips for the 15 frozen prompts with the same CPU generator seeds used on A100. It scores the 16 VBench dimensions.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model mochi_1_preview
~~~
