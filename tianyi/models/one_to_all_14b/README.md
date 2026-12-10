# One-to-All 14B

Example input · [pose-control](pose-control/)

The bundled control folder contains an illustrated character, a foreground mask and a synthetic pose sequence.

```sh
tianyi/models/one_to_all_14b/run.sh --control-dir /workspace/tianyi/models/one_to_all_14b/pose-control --output-dir /outputs/generated
python3 -m evaluation.one_to_all_cartoon.evaluate
```

The author control directory contains `pose.mp4`, `image_input.png`, `pose_input.png`, and `mask_input.png`. The archived A100 run used BF16 with sequential CPU offload, a 384-pixel short side, 49 frames at 24 fps, 20 steps, and image/pose guidance of 2.0/1.5. [Author repository](https://github.com/ssj9596/One-to-All-Animation/tree/b3c9d886c93c43e767b995e93968708ee2d410cb) · [Weights](https://huggingface.co/MochunniaN1/One-to-All-14b/tree/fe3ec24879d90d885c0d472d44c0dba7ca04c269)

The 12 cartoon clips scored **0.9791603632581732** on the VBench I2V subject-similarity dimension. [Evaluation protocol](../../../evaluation/one_to_all_cartoon/README.md)
