# ScoreSDE VE EMA Shapes3D 64 on MLU590

This unconditional ScoreSDE model generates 64 × 64 RGB images. The MLU590 launcher downloads Eurecom's pinned UNet, scheduler and pipeline and runs them with the same FP32 weights, CPU seed generators and 1,000 denoising steps as A100. [Checkpoint and pipeline](https://huggingface.co/eurecom-ds/scoresdeve-ema-shapes3d-64/tree/c6966d261b161d4c2472f73f2554ba9b1fd23cf4)

## Inference

Run from the repository root with the shared MLU590 image.

```sh
bash tianyi/platforms/MLU_590/scoresdeve_ema_shapes3d64/run.sh \
  --seed 59500 --output-dir /outputs/shapes3d
```

## Evaluation

The evaluation generates 100 images with seeds 59500–59599 in two 50-image shards. It scores them on MLU590 with torchvision's ImageNet Inception-v3 and reports the mean and sample standard deviation across ten splits. The corrected MLU590 score was **2.53237 ± 0.29650**. The metric uses only generated images.

```sh
python3 evaluation/inception_score/evaluate_MLU590.py --model scoresdeve_ema_shapes3d64
```
