# LTX 2.3 Image to Video on MetaX C500

LTX 2.3 animates a reference image with a text prompt and generates audio
in the same clip. The shared workflow uses the 22B development checkpoint,
image strength 0.7, 15 BF16 Euler steps, the normal scheduler and guidance 4.
It writes 121 frames at 960 × 544 and 24 fps.
[LTX checkpoint](https://huggingface.co/Lightricks/LTX-2.3/tree/c1521179de480464f366a98a9d9b2acc4cc097b9)
· [Text encoder](https://huggingface.co/Comfy-Org/ltx-2/tree/ccde4ba417d7900669fd56dd292a883cee11ff37)

Build the shared image from the repository root and put your input image in
the host `outputs` directory. The launcher downloads weights on first use.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/ltx23_image_to_video/run.sh \
  --image /outputs/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx23.mp4
```

Evaluation uses the same 15 official condition images, prompts and seeds as
A100 and scores ten dimensions of video.
[VBench I2V setup](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_image_to_video
```
