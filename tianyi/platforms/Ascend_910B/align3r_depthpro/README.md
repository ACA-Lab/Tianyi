# Align3R Depth Pro on Ascend 910B

[Align3R Depth Pro](https://huggingface.co/cyun9286/Align3R_DepthPro_ViTLarge_BaseDecoder_512_dpt/) uses Apple Depth Pro priors to reconstruct two views.

```bash
frames=/workspace/tianyi/models/align3r_depthpro
bash tianyi/platforms/Ascend_910B/align3r_depthpro/run.sh --first "$frames/kitchen-00.jpg" --second "$frames/kitchen-08.jpg" --output /outputs/points.npz
```

[Measure point cloud distance against valid Kinect depths on 7-Scenes Chess](../../../../evaluation/seven_scenes_valid_depth/).

```bash
python3 -m evaluation.seven_scenes_valid_depth.evaluate_ascend910b --model align3r_depthpro
```
