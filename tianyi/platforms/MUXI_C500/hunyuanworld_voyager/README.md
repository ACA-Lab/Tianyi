# HunyuanWorld-Voyager on C500

Voyager generates video and depth from a reference image and camera conditions.
This runner prepares a planar pan-and-zoom sequence and saves the RGB video at
576 × 320 and 24 fps. As on A100, it runs 50 Euler steps with guidance
scale 6, embedded guidance 6 and flow shift 7. The first run downloads the
[Voyager weights](https://huggingface.co/tencent/HunyuanWorld-Voyager), the
HunyuanVideo-I2V VAE and the text encoders.

## Inference

Place the reference image in the host output directory. Set
`MUXI_RENDER_DEVICE` to the allocated card and run the shared C500 image.

```sh
bash tianyi/platforms/MUXI_C500/hunyuanworld_voyager/run.sh \
  --image /outputs/input.jpg --prompt 'A bear swims in a river.' \
  --seed 42 --output /outputs/voyager.mp4
```

## Evaluation

The [VBench-I2V evaluation](../../../../evaluation/vbench_i2v/README.md) uses
15 frozen image-and-prompt pairs and scores nine visual dimensions. Follow
the dataset guide to capture the initial noise on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 \
  --model hunyuanworld_voyager --output-dir outputs/voyager
```
