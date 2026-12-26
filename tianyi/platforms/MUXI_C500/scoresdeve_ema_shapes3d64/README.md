# ScoreSDE VE EMA Shapes3D 64 on MetaX C500

ScoreSDE VE generates unconditional 64 × 64 images from noise. Both platforms
use the public FP32 pipeline, 1,000 denoising steps, and a seeded CPU generator.
[Checkpoint and pipeline](https://huggingface.co/eurecom-ds/scoresdeve-ema-shapes3d-64/tree/c6966d261b161d4c2472f73f2554ba9b1fd23cf4)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
card's render node.

```sh
bash tianyi/platforms/MUXI_C500/scoresdeve_ema_shapes3d64/run.sh \
  --seed 59500 --output-dir /outputs/shapes3d
```

Evaluation generates 100 images in two 50-image groups and computes Inception
Score across ten splits. The C500 evaluator scores the generated images on CPU.
[Evaluation](../../../../evaluation/inception_score/README.md)

```sh
python3 -m evaluation.inception_score.evaluate_MUXIC500
```
