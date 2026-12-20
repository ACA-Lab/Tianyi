# One-to-All 14B on MLU590

[One-to-All](https://github.com/ssj9596/One-to-All-Animation) animates a reference character using poses from a driving video. The 14B model uses a reference image, a mask and pose controls. Inference runs on one MLU590. The CPU holds inactive modules and computes the complex128 rotary embeddings.

## Inference

Place `image_input.png`, `mask_input.png`, `pose_input.png` and `pose.mp4` from the author's preprocessor in `outputs/controls`. Run from the repository root.

```sh
bash tianyi/platforms/MLU_590/one_to_all_14b/run.sh --control-dir /outputs/controls --seed 42
```

The first run downloads the [14B weights](https://huggingface.co/MochunniaN1/One-to-All-14b) and [Wan2.1 text encoder and VAE](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers). The MP4 in `outputs/generated` shows the pose overlay on the left and the generated frames on the right.

## Cartoon evaluation

```sh
python3 evaluation/one_to_all_cartoon/evaluate_MLU590.py --model one_to_all_14b
```

The evaluator downloads all 12 [cartoon pairs](https://huggingface.co/datasets/MochunniaN1/One-to-All-sub) and prepares poses from the first 81 frames. Each run generates 49 frames in 20 steps with an empty prompt and a seed from 42 to 53. VBench measures subject similarity on the right half of each video. The mean and per-video scores are saved to `outputs/one_to_all_14b/scores.json`.
