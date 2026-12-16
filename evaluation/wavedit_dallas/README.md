# WaveDiT Dallas MedicalNet evaluation

```bash
GPU_ID=0 python -m evaluation.wavedit_dallas.evaluate
```

The evaluator generates 100 age-45 volumes with seeds 42–141. It downloads 46 Dallas Lifespan T1 volumes from the 40–50 age band of [OpenNeuro ds004856 v1.3.0](https://openneuro.org/datasets/ds004856/versions/1.3.0). The reference pipeline uses [SynthStrip v1](https://surfer.nmr.mgh.harvard.edu/docs/synthstrip/), ANTs N4 bias correction and AffineFast registration to the 1 mm MNI template.

MedicalNet ResNet-50 layer-four pooled features give a historical **3D FID of 0.00601409** and **KID of 0.0000103361**. This is an unpaired, age-banded distribution comparison. The evaluator writes both metrics and the feature arrays. Use `--score-only` when both processed volume sets are already present.

## MetaX C500

Set `MUXI_RENDER_DEVICE` as described in the [WaveDiT C500 instructions](../../tianyi/platforms/MUXI_C500/wavedit/README.md).
Run the following command from the repository root.

```sh
python3 -m evaluation.wavedit_dallas.evaluate_MUXIC500
```

The evaluator prepares the same 46 Dallas scans on CPU, generates the 100
volumes on C500 and extracts features with the
[MedicalNet ResNet-50](https://huggingface.co/TencentMedicalNet/MedicalNet-Resnet50)
23-dataset checkpoint. It saves `metrics.json` and `features.npz` in
`outputs/wavedit/dallas_muxic500`. Use `--score-only` to reuse both volume sets.
