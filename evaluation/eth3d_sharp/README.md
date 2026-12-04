# Apple SHARP on ETH3D relief

Render both directions for eight frozen pairs at the original 6212 × 4141 resolution. Source views use the calibrated principal point correction. Target views use the published undistorted COLMAP intrinsics and poses. The archived pair means were **0.19815189018845558** DISTS and **0.4839746914803982** LPIPS AlexNet v0.1. [ETH3D dataset](https://www.eth3d.net/datasets)

```sh
bash scripts/run_a100.sh a100-cu124-sharp python -m evaluation.eth3d_sharp.evaluate
```
