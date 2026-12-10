# SCAIL-2 SAT

Example input · [scail2-example](scail2-example/)

```sh
GPU_ID=0,1 tianyi/models/scail2_sat/run.sh --prompt 'A person performs a dance' \
  --condition /workspace/tianyi/models/scail2_sat/scail2-example --seed 42 --output /outputs/dance.mp4
```

The condition directory contains `ref.png`, `ref_mask.png`, `rendered_v2.mp4`,
and `rendered_mask_v2.mp4`. The sampler reads the public SCAIL-2 checkpoint
and shards the denoiser across two A100s.

```sh
GPU_ID=0,1 python3 evaluation/scail2_sat_xdance/evaluate.py
```

The evaluator prepares the 15 archived X-Dance pairs with SAM2 Hiera-Large
and scores 33-frame outputs with the ten VBench-I2V metrics. The archived
macro mean was **0.776176**. This proxy has a static camera target for all
15 cases.
