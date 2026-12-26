# SEINE on MetaX C500

SEINE animates a starting image from a text prompt. The shared A100 and C500 runner uses the author's first-frame mask, FP16 and 250 DDPM steps to generate 16 frames at 560 × 240 and 8 fps. It downloads the [SEINE checkpoint](https://huggingface.co/Vchitect/SEINE/tree/2ffbb98a71b84a0b47f769a5e618c5e82a1f95f9) and [Stable Diffusion 1.4 base](https://huggingface.co/CompVis/stable-diffusion-v1-4/tree/133a221b8aa7292a167afc5127cb63fb5005638b).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE`, and put the starting image in the mounted output directory.

~~~bash
tianyi/platforms/MUXI_C500/seine/run.sh \
  --image /outputs/input.jpg --prompt 'A bear walks through shallow water' \
  --seed 42 --output /outputs/seine.mp4
~~~

The [VBench I2V evaluator](../../../../evaluation/vbench_i2v/README.md) uses the same 15 image and prompt pairs and seeds as A100. It generates the clips and scores ten dimensions on C500.

~~~bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model seine
~~~
