# Syn-dragonsMY control evaluation

The test combines 50 evenly spaced HSV hues with two shapes and uses seed 42 plus the fixture index. Shape is classified by the foreground bounding-box aspect ratio. Color error compares the median body RGB with the requested color. The archived shape accuracy was **0.50** and mean RGB MAE was **60.8433 / 255**.

```sh
bash scripts/run_a100.sh a100-cu124-py310-cpu python -m evaluation.syn_dragons_control.evaluate
```

On MetaX C500, set `MUXI_RENDER_DEVICE` to the allocated render node and use the shared image. The decoder runs on the accelerator with the same CPU-generated latents and scoring code.

```sh
bash scripts/run_muxic500.sh -m evaluation.syn_dragons_control.evaluate_MUXIC500
```
