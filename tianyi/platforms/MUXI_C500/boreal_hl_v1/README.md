# Boreal-HL v1 on MetaX C500

Boreal-HL v1 is a LoRA for HunyuanVideo text-to-video generation. The
C500 preset applies the adapter at strength 0.6 and uses 36 steps to
generate 17 frames at 512 × 512 and 24 fps.

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE` to
the allocated card's render node. The first run downloads the
[HunyuanVideo base][base], [text encoders][encoders] and [adapter][adapter]
from Hugging Face.

~~~sh
tianyi/platforms/MUXI_C500/boreal_hl_v1/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
~~~

The [VBench evaluation][evaluation] generates one clip for each of the
15 frozen prompts and reports the mean over 16 dimensions. The archived
score was 0.669111 on C500 and 0.669741 on A100.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model boreal_hl_v1
~~~

[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[base]: https://huggingface.co/tencent/HunyuanVideo/tree/6204ad6aea1a77ff5aba337c88278bb9500eb37d
[encoders]: https://huggingface.co/FastVideo/FastHunyuan/tree/7113d8031b751b8734bdc08d60d2cbe27b16dca2
[adapter]: https://huggingface.co/kudzueye/boreal-hl-v1/tree/e4e1f396fb85804adbb9dc5396ceffe1e1a9b6d4
[evaluation]: ../../../../evaluation/vbench_t2v/README.md
