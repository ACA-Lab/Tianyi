# Bernini-R LightX2V 4-step on MLU590

The [LightX2V LoRAs](https://huggingface.co/rzgar/Bernini-R-LightX2V-4step-loras) shorten sampling to four steps. The [Bernini-R NVFP4](https://huggingface.co/rzgar/Bernini-R-nvfp4) high-noise expert runs the first two steps. The low-noise expert continues from the same latent for the last two. Both adapters use strength 1.

## Inference

Build the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and run from the repository root. The launcher downloads the [six model files](../../../models/bernini_r_lightx2v_4step/config.json) from Hugging Face on first use.

```bash
bash tianyi/platforms/MLU_590/bernini_r_lightx2v_4step/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

The [shared workflow](../../../models/bernini_r_lightx2v_4step/workflow.json) uses DPM++ 2M SDE, SGM uniform scheduling, CFG 1 and shift 8. The output has 49 frames at 720 × 480 and 16 fps.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model bernini_r_lightx2v_4step
```

The evaluator generates one video per [VBench prompt](../../../../evaluation/vbench_t2v/fixtures.json) with seeds 42–56. It reports the mean of 16 dimensions for this 15-video subset.
