# WaveDiT Base

Generate synthetic structural brain MRI volumes with WaveDiT Base. The launcher downloads the pinned [Base checkpoint](https://huggingface.co/danesed/WaveDiT/tree/649c3523991c9b560c7a0281d795ae1a852de0eb) and uses ten Heun steps. It saves NIfTI volumes at 182×218×182.

```bash
tianyi/platforms/MLU_590/wavedit/run.sh \
  --output-dir /outputs/generated --age 45 --num-samples 1 --seed 42
```

See the [Dallas evaluation](../../../../evaluation/wavedit_dallas/). [Author implementation](https://github.com/sisinflab/WaveDiT/tree/8718f5cd8f22f6f286c2361315aee6b563b62cc2)

The evaluation downloads and registers 46 Dallas T1 reference volumes from
[OpenNeuro][dallas]. It generates 100 age-45 samples and computes MedicalNet
3D FID and KID. Reference preparation uses SynthStrip and the archived MNI affine transforms on CPU.
MedicalNet feature extraction runs on MLU590.

```bash
python3 evaluation/wavedit_dallas/evaluate_MLU590.py --model wavedit
```

[dallas]: https://openneuro.org/datasets/ds004856/versions/1.3.0
