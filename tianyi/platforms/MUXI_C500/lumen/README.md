# Lumen on MetaX C500

Lumen relights a video from a text prompt and a frame-aligned foreground mask. It samples 49 frames at 832 × 480 and uses BF16, 50 denoising steps and tiled VAE. The output MP4 places the source and relit frames side by side at 16 fps. The script downloads the [Lumen checkpoint][lumen] and [Wan components][wan] from Hugging Face.

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE` to the allocated render node. Place the source and mask videos in the repository's `outputs` directory.

~~~sh
tianyi/platforms/MUXI_C500/lumen/run.sh \
  --video /outputs/source.mp4 --mask /outputs/mask.mp4 --seed 42 \
  --prompt '一个人, 在室内, 卧室, 白天, 阳光从窗户照射进来, 洒在屋子里的床上' \
  --output /outputs/relit.mp4
~~~

The [author example evaluation][evaluation] downloads the published source and mask and reports mean foreground SSIM across all 49 frames.

~~~sh
python3 -m evaluation.lumen_relighting.evaluate_MUXIC500
~~~

[lumen]: https://huggingface.co/Kunbyte/Lumen/tree/988e9dd6b7d0d4ccad2caf71aabe85659b227cab
[wan]: https://huggingface.co/alibaba-pai/Wan2.1-Fun-1.3B-Control/tree/ce96ebd52b1134d2c8a903ceb491ab27aa1e5b7c
[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/lumen_relighting/README.md
