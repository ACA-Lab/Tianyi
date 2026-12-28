# Pi3 on Ascend 910B

The runner downloads the [Pi3 weights](https://huggingface.co/yyfz233/Pi3) and saves camera poses, point maps and confidence in one NPZ file.

```bash
bash tianyi/platforms/Ascend_910B/pi3/run.sh \
    --images /workspace/tianyi/models/pi3/kitchen-00.jpg /workspace/tianyi/models/pi3/kitchen-08.jpg \
    --output /outputs/pi3/reconstruction.npz
```

Evaluate 10 scenes from [CO3D](https://huggingface.co/datasets/Caesarrr/co3d_parquet) with eight views per scene.

```bash
python3 -m evaluation.co3d10_pose.evaluate_ascend910b --model pi3
```
