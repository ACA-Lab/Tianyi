# FastHunyuan on MetaX C500

FastHunyuan generates 33-frame videos at 512 × 320 and 24 fps. It uses the
distilled transformer and native HunyuanVideo pipeline with six reverse
Euler flow steps, shift 17, embedded guidance 7 and CPU offload. The first run
downloads the [published checkpoint][weights] from Hugging Face.

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE`.

~~~sh
tianyi/platforms/MUXI_C500/fast_hunyuan/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model fast_hunyuan
~~~

The [VBench evaluation][evaluation] scores one clip per frozen prompt and
averages the 16 dimension scores.

[weights]: https://huggingface.co/FastVideo/FastHunyuan/tree/7113d8031b751b8734bdc08d60d2cbe27b16dca2
[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/vbench_t2v/README.md
