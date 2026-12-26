# SkyReels-A1 identity evaluation

The evaluator downloads a [portrait and driving video](https://github.com/SkyworkAI/SkyReels-A1/tree/ff6892892e1406f6f8c6e8164544b4c374824a8e/assets) from the author. It uses the driving video for motion and the portrait as the identity reference. Both platforms use seed 42 and the same [CPU scorer](score.py).

ArcFace compares the largest face in the portrait with the largest face in each of 16 evenly spaced frames from the 47-frame output. The score is the mean cosine similarity over detected faces. Coverage is the fraction of sampled frames with a detection. These results describe one example pair.

## A100

Follow the [A100 setup](../../tianyi/models/skyreels_a1/README.md) and run from the repository root.

```sh
python3 -m evaluation.skyreels_a1_identity.evaluate
```

## MetaX C500

Build the [shared C500 image](../../tianyi/platforms/MUXI_C500/skyreels_a1/README.md) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
python3 -m evaluation.skyreels_a1_identity.evaluate_MUXIC500
```

The C500 run writes `generated.mp4` and `identity_metrics.json` under `outputs/skyreels_a1_muxic500/` by default. Both platforms detected faces in all 16 frames. Mean similarity was **0.61714** on C500 and **0.61619** on A100.
