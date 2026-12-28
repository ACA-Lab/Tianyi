# CO3D-10 relative camera pose

The frozen subset contains the first 10 sequences in Tianyi’s [50-scene CO3D test selection](../co3d_pose/scenes.json). CO3D v2 provides eight original images and calibrated cameras per sequence. The subset records the archived A100 evaluation and covers 280 relative pose pairs. [CO3D](https://github.com/facebookresearch/co3d) · [Frozen parquet export](https://huggingface.co/datasets/Caesarrr/co3d_parquet/tree/387c4361b46213888fc97a48d97d77bdbe5373e9)

```bash
scripts/run_a100.sh a100-cu124-pi3-eval python -m evaluation.co3d10_pose.evaluate prepare --work-dir /outputs/pi3_co3d10
GPU_ID=0 tianyi/models/pi3/run.sh --requests /outputs/pi3_co3d10/requests.json
scripts/run_a100.sh a100-cu124-pi3-eval python -m evaluation.co3d10_pose.evaluate score --work-dir /outputs/pi3_co3d10
```

The evaluator scores the larger of the relative rotation and translation errors for each pair. It computes AUC@30° for each scene, then averages across scenes and reports the result on a 0–100 scale. The archived Pi3 score was **95.55952380952382**.

For Pi3X, use `tianyi/models/pi3x/run.sh` in the inference step. Use a separate work directory, such as `/outputs/pi3x_co3d10`, in all three commands to keep the two sets of predictions. The archived RGB-only Pi3X score was **95.75**.

## MetaX C500

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. Both models use the same CO3D-10 preparation and scoring code, with inference on the selected card.

```sh
python3 -m evaluation.co3d10_pose.evaluate_MUXIC500 --model pi3
python3 -m evaluation.co3d10_pose.evaluate_MUXIC500 --model pi3x
```

Outputs and per-scene scores are written to `outputs/<model>/co3d10_pose/` by default. [Pi3 inference](../../tianyi/platforms/MUXI_C500/pi3/README.md) · [Pi3X inference](../../tianyi/platforms/MUXI_C500/pi3x/README.md)

## Ascend 910B

```bash
python3 -m evaluation.co3d10_pose.evaluate_ascend910b --model pi3
python3 -m evaluation.co3d10_pose.evaluate_ascend910b --model pi3x
```

Per-scene scores and mean AUC at 30° are saved in `outputs/<model>/co3d10_pose_ascend910b/metrics.json`.
