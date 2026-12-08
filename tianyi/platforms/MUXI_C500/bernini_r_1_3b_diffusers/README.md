# Bernini-R 1.3B Diffusers

Bernini-R 1.3B generates video from a text prompt. The shared A100 pipeline
generates 81 frames at 848 × 480 and 16 fps with 40 UniPC steps and
`t2v` guidance. The launcher downloads the pinned Diffusers model on first use.
[Published weights](https://huggingface.co/ByteDance/Bernini-R-1.3B-Diffusers/tree/ff4c5d4d2d31365c2ffeb30e9753065ee18f58ce)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node.

```sh
bash tianyi/platforms/MUXI_C500/bernini_r_1_3b_diffusers/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/bernini-r/sample.mp4
```

The 15-prompt VBench evaluation scores the same 16 dimensions on CPU. The
archived mean was **0.706302** on C500 and **0.706176** on A100.
[Evaluation protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model bernini_r_1_3b_diffusers
```
