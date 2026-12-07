# LucidFusion relative pose on GSO-10

The evaluator prepares four RGB views and depth-valid masks per object from IBRNet's public Google Scanned Objects renders. Using the frozen ten-object selection, it estimates camera pose with crop-adjusted intrinsics and reports AUC@20° over all 60 relative-pose pairs. [Public IBRNet renders](https://drive.google.com/uc?id=1tKHhH-L1viCvTuBO1xg--B_ioK7JUrrE)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` before running evaluation. The evaluator saves the coordinate maps under `pointmaps/` and the scores in `metrics.json` within `--output-dir`. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.lucidfusion_gso_pose.evaluate_MUXIC500
```
