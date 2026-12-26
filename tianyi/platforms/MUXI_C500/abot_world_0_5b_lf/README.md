# ABot-World 0.5B LF on MetaX C500

ABot-World rolls out a scene from an initial image and a text prompt. The C500 launcher uses the same BF16 checkpoint and generation settings as A100. It advances with the `W` action for two blocks, with four denoising steps per block. The TAE decoder writes a 1280 × 704 clip with 21 frames at 12 fps. [Published weights](https://huggingface.co/acvlab/ABot-World-0-5B-LF/tree/d26a3003701e70d38cd17e2af2faf63bd4ff7632)

Use the shared C500 image and set `MUXI_RENDER_DEVICE`. The launcher downloads the checkpoint on first use.

Example input · [path.jpg](../../../models/abot_world_0_5b_lf/path.jpg)

```sh
bash tianyi/platforms/MUXI_C500/abot_world_0_5b_lf/run.sh \
  --image /workspace/tianyi/models/abot_world_0_5b_lf/path.jpg \
  --prompt 'A stone castle above a rocky hillside' \
  --seed 42 --output /outputs/forest.mp4
```

The evaluator uses the same 15 VBench-I2V images, prompts and seeds as A100. With the same evaluator, C500 scored 0.797044 and the A100 clips scored 0.797434. [Dataset and evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model abot_world_0_5b_lf
```
