# SHINE SHUTTLE V1 on MLU590

[SHINE SHUTTLE](https://huggingface.co/DREX-Institute/SHINE_SHUTTLE-V1) adds motion to an EpicRealism image model through AnimateDiff v1.5.3. The [A100 pipeline](../../../models/shine_shuttle_v1/infer.py) applies the LoRA at strength 0.5 and extends the 32 temporal positions to 49. MLU590 processes attention queries in blocks to limit memory use.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/Dockerfile_MLU590). The first run fetches the [pinned weights and configuration](../../../models/shine_shuttle_v1/config.json) from Hugging Face and ModelScope. The CPU holds idle components while the MLU runs the active one in FP32.

```bash
bash tianyi/platforms/MLU_590/shine_shuttle_v1/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

The sampler uses 30 DDIM steps and guidance scale 7.5. Each video has 49 frames at 848 × 480 and 16 fps.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model shine_shuttle_v1
```

The evaluator generates one video for each of the [15 VBench prompts](../../../../evaluation/vbench_t2v/fixtures.json) with seeds 42–56. It reports the mean across 16 dimensions.
