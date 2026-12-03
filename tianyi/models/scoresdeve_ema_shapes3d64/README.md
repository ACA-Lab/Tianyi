# ScoreSDE VE EMA Shapes3D 64

Generate an unconditional 64×64 RGB image on one A100. The launcher downloads the [Eurecom checkpoint and pipeline](https://huggingface.co/eurecom-ds/scoresdeve-ema-shapes3d-64/tree/c6966d261b161d4c2472f73f2554ba9b1fd23cf4) from Hugging Face.

```bash
tianyi/models/scoresdeve_ema_shapes3d64/run.sh --seed 59500 --output-dir /outputs/shapes3d
python3 -m evaluation.inception_score.evaluate
```

The evaluation generates 100 images with seeds 59500–59599 and 1,000 denoising steps. It preserves the two 50-image shards and runs them in sequence on one A100. Inception Score uses torchvision's ImageNet Inception-v3 and reports the mean and sample standard deviation across ten equal splits. The archived result was **2.5288 ± 0.2972**. Shapes3D has no official test split, so this score uses only generated images and serves as a generic proxy.
