# Asset Harvester

Build a Gaussian PLY from two calibrated views on one 910B. The launcher downloads [Asset Harvester](https://huggingface.co/nvidia/asset-harvester), [C-RADIO](https://huggingface.co/nvidia/C-RADIO) and the [DC-AE weights](https://modelscope.cn/models/mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers).

```bash
bash tianyi/platforms/Ascend_910B/asset_harvester/run.sh \
    --data-root /workspace/tianyi/models/asset_harvester/av-example --output-dir /outputs/asset_harvester
```

The [NVIDIA AV example](https://github.com/NVIDIA/asset-harvester/tree/fc581868172b284ca50a1fa70825e73769791713/data_samples/rectified_AV_objects) downloads automatically. Evaluation uses 10 steps and seed 42, then measures PSNR on the other three views.

```bash
python -m evaluation.asset_harvester_av.evaluate_ascend910b
```
