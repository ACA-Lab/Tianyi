# Open-Sora Plan v1.3 on MLU590

[Open-Sora Plan](https://github.com/PKU-YuanGroup/Open-Sora-Plan/tree/v1.3.1) generates a video from a text prompt. This entry uses the [v1.3.0 checkpoint](https://huggingface.co/LanguageBind/Open-Sora-Plan-v1.3.0) with the v1.3.1 inference code. The denoiser and video autoencoder run in FP16. The mT5 encoder retains its FP32 feed-forward output weights.

## Inference

Build the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and run from the repository root. The first run downloads the video model, autoencoder and [mT5-XXL](https://huggingface.co/google/mt5-xxl) from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/open_sora_plan_v13/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

The [settings](config.json) match the A100 run with 30 Euler ancestral steps and guidance scale 7.5. Each 640 × 352 video has 33 frames at 18 fps.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model open_sora_plan_v13
```

The evaluator uses the [15 VBench prompts](../../../../evaluation/vbench_t2v/fixtures.json) verbatim and generates one video per prompt with seeds 42–56. It reports the mean across 16 dimensions for this short-clip evaluation.
