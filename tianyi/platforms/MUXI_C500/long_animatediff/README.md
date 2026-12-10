# LongAnimateDiff on MetaX C500

LongAnimateDiff adds motion to Stable Diffusion 1.5. This preset generates
32 frames at 512 × 512 and 8 fps using FP16, 30 DDIM steps and guidance 7.5.

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE`. The
first run downloads the [motion checkpoint][motion], [SD 1.5 weights][base]
and configuration from Hugging Face and ModelScope.

~~~sh
tianyi/platforms/MUXI_C500/long_animatediff/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
~~~

The [VBench evaluation][evaluation] generates one clip for each of the 15
frozen prompts and averages all 16 dimensions on CPU.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model long_animatediff
~~~

[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[motion]: https://huggingface.co/Lightricks/LongAnimateDiff/tree/673284ae54dcfffa2ede56fa12d59233f50a1395
[base]: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14
[evaluation]: ../../../../evaluation/vbench_t2v/README.md
