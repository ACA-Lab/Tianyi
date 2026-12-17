# HY-Motion 1.0 on MLU590

[Tencent’s HY-Motion 1.0](https://huggingface.co/tencent/HY-Motion-1.0) turns a text description into 3D human motion. It encodes the prompt with Qwen3-8B and CLIP-L and generates 120 frames at 30 fps. The full checkpoint uses 50 Euler steps, guidance 5 and seed 42.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/Dockerfile_MLU590). The first run downloads the [pinned weights](../../../models/hy_motion_1_0/config.json) from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/hy_motion_1_0/run.sh --prompt "A person raises both hands overhead and then lowers them." --output-dir /outputs/motion
```

The SMPL poses and root motion are in `outputs/motion/motion_000.npz`.

## Evaluation

```sh
python3 evaluation/hy_motion_ssae/evaluate_MLU590.py --model hy_motion_1_0
```

[SSAE](../../../../evaluation/hy_motion_ssae) renders 100 motions with the author’s wooden mesh. Qwen2.5-VL-3B runs on the same card and answers 324 questions. The Yes rate and individual answers are in `outputs/hy_motion_1_0/ssae-mlu590/`.
