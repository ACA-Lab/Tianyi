# Wan2.1 Fun Control 14B Q4_K_M

The A100 workflow uses the [city96 GGUF](https://huggingface.co/city96/Wan2.1-Fun-14B-Control-gguf) with the Wan 2.1 text encoder and VAE. It generates a 49-frame, 832 × 480 WebP at 16 FPS.

Example input · [dancer-pose.mp4](dancer-pose.mp4)

```bash
tianyi/models/wan21_fun_control_14b_q4_k_m/run.sh \
  --control /workspace/tianyi/models/wan21_fun_control_14b_q4_k_m/dancer-pose.mp4 --output /outputs/generated.webp
```

Use `--control-url` to download the control clip from an HTTPS URL. The original fixture is `source_validation/control.mp4` in the AOSS archive `s3://cq02a-aoss/result_pass/M000370-wanfun-control-vbench-proxy-20261124/`. Its SHA-256 is `466177c2cf101c1ab30d877b61122576f31432a74da156e65a157bcebf715a2c`. The defaults in the workflow use the archived prompt and seed 370.

## Evaluation

```bash
scripts/run_a100.sh a100-cu117-xdance python -m evaluation.wan21_fun_control_vbench.evaluate \
  --ffmpeg /opt/tianyi/xdance/bin/ffmpeg \
  --video /outputs/generated.webp --output /outputs/vbench_metrics.json
```

The archived single-clip VBench 0.1.5 mean was **0.7342930035250731**. The scorer converts the decoded WebP frames to FFV1 and averages nine visual quality dimensions. The dog clip has no human-action label. The score measures the generated clip's visual quality across those dimensions.
