# LTX-2 Camera Control Dolly Left on MLU590

The [Dolly Left LoRA](https://huggingface.co/Lightricks/LTX-2-19b-LoRA-Camera-Control-Dolly-Left) moves the camera to the left. The [two-stage workflow](../../../models/ltx2_camera_dolly_left/workflow.json) runs 20 steps at 512 × 320 with guidance 4, doubles the spatial resolution, then runs three steps with guidance 1. Both samplers use the same seed. The result has 121 frames at 24 fps with audio.

## Inference

The [shared image](../../../../dockerfiles/README.md#mlu590-images) includes RES4LYF. The launcher downloads the five pinned checkpoints from Hugging Face. The MLU runs the denoiser. The CPU handles the VAE and the sampler's FP64 calculations.

```bash
tianyi/platforms/MLU_590/ltx2_camera_dolly_left/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/dolly-left.mp4
```

## Evaluation

The [15 VBench prompts](../../../../evaluation/vbench_t2v/fixtures.json) use seeds 42–56. The 16-dimension average was **0.638328** on MLU590 and **0.642156** on A100. The three CLIP metrics run on MLU590 and the other 13 run on CPU.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx2_camera_dolly_left
```
