# NAVA on MetaX C500

NAVA generates video and synchronized audio from a text prompt. The FP8
checkpoint uses BF16 sampling with 50 steps and generates 145 frames
at 1280 × 704 and 24 fps.

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE` to
the allocated card's render node. The first run downloads the [NAVA
checkpoint, text encoder and audio and video VAEs][weights] from Hugging Face.

~~~sh
tianyi/platforms/MUXI_C500/nava/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
~~~

The [VBench evaluation][evaluation] generates 15 clips and averages
the 16 official dimensions. The archived score was 0.630970 on C500
and 0.608529 on A100.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model nava
~~~

[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[weights]: https://huggingface.co/baidu/NAVA/tree/16c20287c79c0085ebc8213ca7894701948891f0
[evaluation]: ../../../../evaluation/vbench_t2v/README.md
