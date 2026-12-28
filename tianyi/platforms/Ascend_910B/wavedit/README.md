# WaveDiT Base on Ascend 910B

The launcher downloads [WaveDiT Base](https://huggingface.co/danesed/WaveDiT) and saves a 182×218×182 NIfTI volume after ten Heun steps.

```bash
tianyi/platforms/Ascend_910B/wavedit/run.sh --output-dir /outputs/generated --age 45 --seed 42
python -m evaluation.wavedit_dallas.evaluate_ascend910b
```

The [Dallas evaluation](../../../../evaluation/wavedit_dallas/) uses the same 46 [OpenNeuro scans](https://openneuro.org/datasets/ds004856/versions/1.3.0) and fixed registration transforms as A100. It scores 100 age-45 samples with [MedicalNet ResNet-50](https://huggingface.co/TencentMedicalNet/MedicalNet-Resnet50) on CPU.
