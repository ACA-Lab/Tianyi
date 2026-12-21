# Cinemo on MetaX C500

Cinemo turns a reference image and a prompt into a short video. It generates
15 frames and prepends the reconstructed reference frame. The C500 launcher
uses the A100 sampler with 50 DDIM steps, guidance 7.5 and motion bucket 8.

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500),
set `MUXI_RENDER_DEVICE` and place the reference image at `outputs/input.jpg`.
The launcher downloads the [Cinemo weights](https://huggingface.co/maxin-cn/Cinemo)
and writes a 512 × 320 video at 8 fps.

```sh
bash tianyi/platforms/MUXI_C500/cinemo/run.sh \
  --image /outputs/input.jpg --prompt 'A bear fishing in a stream' \
  --seed 42 --output /outputs/cinemo/sample.mp4
```

## Evaluation

The [VBench-I2V evaluator](../../../../evaluation/vbench_i2v/README.md)
prepares 15 image and prompt pairs, generates the clips and averages ten
dimension scores. Cinemo scored **0.791323** on C500 and **0.811726** on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model cinemo
```
