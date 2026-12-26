# WaveDiT Base on MetaX C500

[WaveDiT](https://github.com/sisinflab/WaveDiT) generates a synthetic 3D brain MRI
from an age in years. The C500 launcher uses the [A100 inference code](../../../models/wavedit/infer.py)
to download the [Base checkpoint](https://huggingface.co/danesed/WaveDiT)
and sample with 10 Heun steps and guidance scale 1.0.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. This example
writes one 182×218×182 NIfTI volume to `outputs/generated`.

```sh
bash tianyi/platforms/MUXI_C500/wavedit/run.sh \
  --output-dir /outputs/generated --age 45 --num-samples 1 --seed 42
```

## Evaluation

The [Dallas evaluation](../../../../evaluation/wavedit_dallas/README.md)
compares 100 generated volumes with 46 reference scans using MedicalNet
features. It reports 3D FID and KID.

```sh
python3 -m evaluation.wavedit_dallas.evaluate_MUXIC500
```
