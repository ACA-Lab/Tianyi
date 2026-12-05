# WaveDiT Base

Generate synthetic structural brain MRI volumes with WaveDiT Base. The launcher downloads the pinned [Base checkpoint](https://huggingface.co/danesed/WaveDiT/tree/649c3523991c9b560c7a0281d795ae1a852de0eb) and uses ten Heun steps. It saves NIfTI volumes at 182×218×182.

```bash
GPU_ID=0 tianyi/models/wavedit/run.sh \
  --output-dir /outputs/generated --age 45 --num-samples 1 --seed 42
```

See the [Dallas evaluation](../../../evaluation/wavedit_dallas/). [Author implementation](https://github.com/sisinflab/WaveDiT/tree/8718f5cd8f22f6f286c2361315aee6b563b62cc2)
