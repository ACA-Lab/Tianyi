# ReactiveGWM SF3 Transfer

The runner fetches the six SF3 examples from the [author's pinned source](https://github.com/YeyingLab/ReactiveGWM/tree/2d30f7a81507d9ba32edbbfadf412c77202a6280/inference/examples/SF3) and loads the [SF3 Transfer checkpoint](https://huggingface.co/YeyingLab/ReactiveGWM-Models) and the Wan 2.2 text encoder and VAE from Hugging Face. Each example generates 101 frames at 832 × 480 and 20 FPS. The archived run split the six cases across two A100s, one GPU per process. See the model card for usage and licensing terms.

```bash
tianyi/models/reactivegwm_sf3/run.sh
scripts/run_a100.sh a100-cu117-vbench python -m evaluation.reactivegwm_sf3.evaluate
```

The archived **0.9204266964395841** is the mean VBench-I2V `i2v_subject` score over the six examples. All six examples use the same reference image. The score measures subject appearance and temporal consistency.
