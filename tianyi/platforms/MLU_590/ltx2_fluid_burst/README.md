# LTX-2 Fluid Burst on MLU590

[Fluid Burst](https://huggingface.co/oumoumad/fluid-burst/tree/670d5b3698faec871f1f50c0703ff9b7ccbaf500)
is a motion LoRA for LTX-2 19B. The [A100 workflow](../../../models/ltx19_t2v_workflow.json)
uses the FP8 checkpoint, Fluid Burst at strength 1.0 and the distilled LoRA at 0.5.
Eight Euler ancestral CFG++ steps with CFG 4 produce 65 frames at 576 × 320 and 24 fps.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The runner downloads the checkpoint, Gemma encoder and both LoRAs from Hugging Face.
The denoiser runs on MLU590 in BF16 and the VAE decodes on CPU.

```bash
tianyi/platforms/MLU_590/ltx2_fluid_burst/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts with seeds 42–56.
The prompts omit the `FLUIDBURST` trigger. The score averages 16 dimensions,
including five object and scene checks run on CPU.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx2_fluid_burst
```
