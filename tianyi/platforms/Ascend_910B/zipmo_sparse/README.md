# ZipMo Sparse on Ascend 910B

Predict four trajectories per query with the [ZipMo checkpoint](https://huggingface.co/CompVis/ZipMo) and the bundled mug clip.

```sh
tianyi/platforms/Ascend_910B/zipmo_sparse/run.sh \
  --video-dir tianyi/models/zipmo_sparse/videos \
  --tracks tianyi/models/zipmo_sparse/mug-tracks.pt --output /outputs/results.pt
```

The [Pexels evaluation](../../../../evaluation/zipmo_pexels/README.md) downloads ten clips and their tracks. It reports Min_MSE at four pokes using seed 43 and 50 steps.

```sh
python3 -m evaluation.zipmo_pexels.evaluate_ascend910b
```
