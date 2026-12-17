# Mochi FP8 (calcuis) on MLU590

[calcuis/mochi](https://huggingface.co/calcuis/mochi/tree/54a99c5a80694efcb29b454cf2e1c731682b8a85) packages the Mochi text-to-video model as three FP8 checkpoints. The transformer runs in BF16 on one MLU590. T5 and the VAE run on CPU in FP16 and FP32 respectively.

## Inference

Run from the repository root. The first run downloads all three checkpoints from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/calcuis_mochi_fp8/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

The [ComfyUI workflow](../../../models/calcuis_mochi_fp8/workflow.json) uses 30 Euler steps, the simple schedule and CFG 4.5. It generates 25 frames at 512 × 512 and 24 fps. The script decodes the animated WebP and writes the RGB frames to a lossless H.264 video.

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model calcuis_mochi_fp8
```

The evaluator runs the same workflow for 15 VBench prompts with seeds 42–56. It scores the clips on CPU and reports the mean over 16 dimensions.
