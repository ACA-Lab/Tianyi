# SAIL-Recon on Ascend 910B

Estimate world-to-camera poses from ordered views. The first run downloads the [SAIL-Recon weights](https://huggingface.co/HKUST-SAIL/SAIL-Recon/tree/a1a19b873cef76e1869a6e6e53aef308254cb3bc).

```bash
tianyi/platforms/Ascend_910B/sail_recon/run.sh \
    --images /workspace/tianyi/models/sail_recon/kitchen-00.jpg /workspace/tianyi/models/sail_recon/kitchen-08.jpg \
    --output /outputs/poses.npz
```

Evaluate AUC@30° over 50 [CO3D](https://huggingface.co/datasets/Caesarrr/co3d_parquet) scenes, with eight views and 28 camera pairs per scene.

```bash
python3 -m evaluation.co3d_sail_recon.evaluate_ascend910b
```
