# ReactiveGWM SF3 Transfer on MetaX C500

ReactiveGWM generates Street Fighter III gameplay from a reference image,
recorded controller inputs and an opponent-behavior prompt. The runner
downloads the author's six examples and loads the SF3 Transfer checkpoint
with the Wan 2.2 text encoder and VAE.
[Author examples](https://github.com/YeyingLab/ReactiveGWM/tree/2d30f7a81507d9ba32edbbfadf412c77202a6280/inference/examples/SF3) · [SF3 weights](https://huggingface.co/YeyingLab/ReactiveGWM-Models/tree/09d5c731fc31c49300356a29d19dd1fab73457a6/SF3) · [Wan 2.2 weights](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e)

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated card. Run all six examples with
the command below, or pass `--positions 0` for the first example.

```bash
tianyi/platforms/MUXI_C500/reactivegwm_sf3/run.sh
```

Each BF16 run produces 101 frames at 832 × 480 and 20 fps with 30 steps,
CFG 5 and action CFG 1.

## Evaluation

The [evaluation](../../../../evaluation/reactivegwm_sf3/)
scores the six generated clips against their shared reference image.

Run all six examples first. If you changed `TIANYI_OUTPUT_DIR`, pass the
same host directory to the evaluator with `--output-dir`.

```sh
python3 -m evaluation.reactivegwm_sf3.evaluate_MUXIC500
```
