# One-to-All 1.3B on MLU590

[One-to-All](https://github.com/ssj9596/One-to-All-Animation) animates a person in a reference image using a sequence of body poses. The runner loads the [1.3B checkpoint](https://huggingface.co/MochunniaN1/One-to-All-1.3b_2) and the Wan2.1 text encoder and VAE from Hugging Face.

## Inference

The control files are `pose.mp4`, `image_input.png`, `pose_input.png` and `mask_input.png`.

Example input · [pose-control](../../../models/one_to_all_13b/pose-control/)

```sh
bash tianyi/platforms/MLU_590/one_to_all_13b/run.sh \
  --control-dir /workspace/tianyi/models/one_to_all_13b/pose-control
```

The MLU runs the three networks in BF16. Rotary embeddings use complex128 on CPU. The runner saves individual PNG frames and a side-by-side video under `outputs/generated`.

## Evaluation

```sh
python3 evaluation/one_to_all_davis/evaluate_MLU590.py --model one_to_all_13b
```

The command downloads DAVIS 2017 and prepares controls for 15 clips with WanPose on CPU. Each clip uses 41 frames at 672 × 384 and 24 fps, seed 42, 30 steps, image guidance 2.5 and pose guidance 1.5.

WanPose compares the generated frames with the source every fourth frame. The mean body PCK@0.1 was 0.04528 on MLU590 and 0.04619 on A100. See `outputs/one_to_all_13b/scores.json` for per-clip results.
