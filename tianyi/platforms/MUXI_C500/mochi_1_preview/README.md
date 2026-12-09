# Mochi 1 Preview on MetaX C500

Mochi 1 Preview generates video from a text prompt. The FP32 checkpoint uses BF16 autocast, sequential CPU offload and tiled VAE decoding. The preset runs 64 steps at guidance 4.5 and decodes 79 frames at 848 × 480 and 30 fps from an 84-frame request. [Checkpoint](https://huggingface.co/genmo/mochi-1-preview/tree/14be5fcea23095ed330cb214647916a451e38b6e)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`. The launcher downloads the same files used on A100 from a pinned Hugging Face mirror. [Download mirror](https://huggingface.co/Xhdyecwig/mochi-1-preview/tree/969ac465e6fc593b3f0dd8f4b66ef58a0d49a32a)

~~~sh
tianyi/platforms/MUXI_C500/mochi_1_preview/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
~~~

The [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) generates clips for the 15 frozen prompts with the same CPU generator seeds used on A100. It scores the 16 VBench dimensions.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model mochi_1_preview
~~~
