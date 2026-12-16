# AnimateDiff SDXL Motion Adapter Beta on MLU590

[Warvito’s motion adapter](https://huggingface.co/Warvito/animatediff-motion-adapter-sdxl-v1-0-beta) adds temporal layers to SDXL 1.0. It generates 16 frames at 768 × 768 and 4 fps. Both platforms use the [same configuration](../../../models/animatediff_motion_sdxl_beta/config.json) for the motion UNet initialization, 30 Euler steps and guidance scale 7.

## Inference

Run from the repository root with the shared MLU590 image and [A100 noise tables](../chronoedit_14b/README.md#inference). The first run downloads SDXL from ModelScope and the FP16 adapter from Hugging Face. The pipeline stays on the MLU and decodes frames in FP32.

```sh
bash tianyi/platforms/MLU_590/animatediff_motion_sdxl_beta/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/animatediff_motion_sdxl_beta/sample.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model animatediff_motion_sdxl_beta
```

The [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts and seeds 42–56. The encoder preserves the original RGB frames in a lossless MP4. The CPU scorer averages 16 dimensions.
