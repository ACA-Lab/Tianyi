# Pi3X on Ascend 910B

The runner downloads the [Pi3X weights](https://huggingface.co/yyfz233/Pi3X) (CC BY-NC 4.0) and saves camera poses, point maps and confidence in one NPZ file. Pi3X uses RGB images only, with all priors disabled.

```bash
bash tianyi/platforms/Ascend_910B/pi3x/run.sh \
    --images /workspace/tianyi/models/pi3x/kitchen-00.jpg /workspace/tianyi/models/pi3x/kitchen-08.jpg \
    --output /outputs/pi3x/reconstruction.npz
```

Evaluate 10 scenes from [CO3D](https://huggingface.co/datasets/Caesarrr/co3d_parquet) with eight views per scene.

```bash
python3 -m evaluation.co3d10_pose.evaluate_ascend910b --model pi3x
```
