# WaveDiT Base on Ascend 910B

The launcher downloads [WaveDiT Base](https://huggingface.co/danesed/WaveDiT) and saves a 182×218×182 NIfTI volume after ten Heun steps.

```bash
tianyi/platforms/Ascend_910B/wavedit/run.sh --output-dir /outputs/generated --age 45 --seed 42
python -m evaluation.wavedit_dallas.evaluate_ascend910b
```

The [Dallas evaluation](../../../../evaluation/wavedit_dallas/) compares 100 age-45 samples with 46 [OpenNeuro scans](https://openneuro.org/datasets/ds004856/versions/1.3.0) using [MedicalNet ResNet-50](https://huggingface.co/TencentMedicalNet/MedicalNet-Resnet50) on CPU. The original run reused registered scans. Fresh registration can change FID and KID slightly.
