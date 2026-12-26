# VidToMe on MetaX C500

VidToMe edits a source video with text prompts, using DDIM inversion and
token merging across frames. The C500 preset processes 16 frames at
512 × 512 in FP16 with 30 inversion steps, 30 editing steps and guidance 7.5.

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE`. Put
the source video in the repository's `outputs` directory. The first run
downloads [Stable Diffusion 1.5][weights] and the [CLIP encoder][clip].

~~~sh
tianyi/platforms/MUXI_C500/vidtome/run.sh \
  --video /outputs/bicycle.mp4 \
  --source-prompt 'A cyclist riding a bicycle along an outdoor path' \
  --edit-prompt 'A cyclist riding a bicycle along an outdoor path, rendered as a detailed watercolor illustration' \
  --seed 42 --output-dir /outputs/watercolor
~~~

The output directory contains edited PNG frames and an MP4. The
[evaluation][evaluation] downloads DAVIS 2017 and measures CLIP
alignment with the edit prompts over 15 clips.

~~~sh
python3 -m evaluation.davis_vidtome.evaluate_MUXIC500
~~~

[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[weights]: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14
[clip]: https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41
[evaluation]: ../../../../evaluation/davis_vidtome/README.md
