# ROSE on MetaX C500

ROSE removes masked objects and their effects from video. The mask should be white over areas to remove and black elsewhere. The default command processes 17 frames at 720 × 480 with 50 denoising steps in FP16 and writes a 15 fps clip. It downloads the [ROSE transformer][rose] and [Wan components][wan] from Hugging Face.

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE` to the allocated render node. Place the source and mask videos in the repository's `outputs` directory.

~~~sh
tianyi/platforms/MUXI_C500/rose/run.sh \
  --video /outputs/input.mp4 --mask /outputs/mask.mp4 --seed 42 \
  --output /outputs/removed.mp4
~~~

The [ROSE-Bench evaluation][evaluation] uses 60 paired video windows and reports RGB PSNR, SSIM and LPIPS-Alex.

~~~sh
python3 -m evaluation.rose_bench.evaluate_MUXIC500
~~~

[rose]: https://huggingface.co/Kunbyte/ROSE/tree/8a5e57c9f25e73a4b62d324719cdf3367c13df59
[wan]: https://huggingface.co/alibaba-pai/Wan2.1-Fun-1.3B-InP/tree/9bcbbcf673c0e6a996df6f3f25bee596ffa36d47
[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/rose_bench/README.md
