# Flash SD3 on MetaX C500

Flash SD3 adapts Stable Diffusion 3 Medium to generate 1024 × 1024 images in four steps. It uses the same FP16 weights, two CLIP text encoders and Flash Euler scheduler as the A100 runner. The launcher downloads the [Jasper adapter](https://huggingface.co/jasperai/flash-sd3/tree/fb184d916f9193a81a4264758eb0ebbff1c56b69) and [SD3 Medium base](https://modelscope.cn/models/stabilityai/stable-diffusion-3-medium-diffusers/files?Revision=df43a3967b6129b45c7298ed587c59bf4a709531).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`.

~~~bash
tianyi/platforms/MUXI_C500/flash_sd3/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
~~~

The [GenEval evaluator](../../../../evaluation/geneval/README.md) generates one image for each of the same 100 prompts and GPU seeds used on A100. Mask2Former detection and CLIP scoring run on C500.

~~~bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flash_sd3
~~~
