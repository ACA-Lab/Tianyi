# Score SDE VE Shapes3D on Ascend 910B

Generate one image with the [Hugging Face checkpoint](https://huggingface.co/eurecom-ds/scoresdeve-ema-shapes3d-64/tree/c6966d261b161d4c2472f73f2554ba9b1fd23cf4) and 1,000 FP32 sampling steps.

```bash
bash tianyi/platforms/Ascend_910B/scoresdeve_ema_shapes3d64/run.sh --seed 59500 --output-dir /outputs/scoresdeve_ema_shapes3d64
```

Compute Inception Score over two 50-image shards, starting at seeds 59500 and 59550.

```bash
python3 -m evaluation.inception_score.evaluate_ascend910b
```
