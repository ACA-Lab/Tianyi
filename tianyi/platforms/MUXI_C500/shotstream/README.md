# ShotStream on MetaX C500

ShotStream generates a single shot from a text prompt. Its causal sampler
uses the merged checkpoint and Wan2.1-T2V-1.3B in BF16, with the original
four denoising timesteps. It produces 81 frames at 832 × 480 and 16 fps.
[Published weights](https://huggingface.co/KlingTeam/ShotStream/tree/5e5e9fce0112e4bec5f5990c0615702509e9e72f)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE`. The launcher
downloads the ShotStream and Wan2.1 weights on first use.
[Shared C500 Dockerfile](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/shotstream/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/shotstream.mp4
```

## Evaluation

The 15-prompt VBench run averages 16 dimensions. With the same H.264
encoder and CPU scoring, C500 scored **0.671148** and A100 scored **0.642693**.
[VBench evaluation](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model shotstream
```
