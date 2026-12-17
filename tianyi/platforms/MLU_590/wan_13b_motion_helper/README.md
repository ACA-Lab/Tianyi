# Wan 1.3B Motion Helper on MLU590

Motion Helper is a rank-64 LoRA for the epoch-10 Wan 1.3B text-to-video model. The [ComfyUI workflow](../../../models/wan_13b_motion_helper/workflow.json) reads alpha 1 from the adapter and uses strength 1.0. The denoiser runs in FP16 and the VAE in BF16 on MLU590. The FP16 text encoder runs on CPU.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/Dockerfile_MLU590). The first run downloads the [four model files](../../../models/wan_13b_motion_helper/config.json) from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/wan_13b_motion_helper/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/motion.mp4
```

The sampler uses 16 Euler steps, CFG 5 and shift 5. The output is an 832 × 480 video with 81 frames at 16 fps.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan_13b_motion_helper
```

This limited VBench run uses 15 general prompts and seeds 42–56. Each clip starts in a fresh ComfyUI process. The mean across 16 dimensions was 0.353564 on MLU590 and 0.352879 on A100.
